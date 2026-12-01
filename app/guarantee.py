"""Recovery-point guarantees for near-missing blocks.

When several restore points are being recovered at the same time, an operator
may pick one of them and set aside one whole-block fetch for each of its
near-missing / verification-failing blocks.  That set-aside is a *guarantee*:
guaranteed bytes live in the ledger's dedicated account, so ordinary traffic
and retries cannot spend them.

Semantics:

* Setting a guarantee takes the block list from the manifest and the near
  store as it is at that moment.  Blocks that verify locally are not
  guaranteed (a later local failure simply means the shared balance is used).
  Blocks that already spent a guaranteed attempt for that restore point are
  not guaranteed again: the near store is never back-filled, so a successful
  fetch would otherwise look "missing" forever and earn a second chance.
* The first origin fetch of a guaranteed block consumes its set-aside and
  uses that reservation for the whole transfer.  Retries and unguaranteed
  blocks may only use the shared balance.
* Transfers settle exactly as before: charged bytes reduce usage, the unused
  part of the reservation returns to the shared balance (it is *not* re-held
  for the block, because the one guaranteed attempt was already used).
* Switching to another restore point may reuse whatever the old guarantee has
  not spent yet.  If the shared balance plus that unused part cannot cover the
  new point, nothing changes and the old guarantee stays in force.
* Releasing, switching and setting a guarantee never touch in-flight fetches:
  a reservation already handed to a fetch is accounted for independently of
  the guarantee bookkeeping.

All methods are synchronous for the same reason as the ledger: the API runs a
single asyncio event loop, so no lock is needed and a cancelled request cannot
skip a refund.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from common.manifest import BackupManifest

from .budget import EgressLedger
from .errors import GuaranteeUnfunded
from .store import NearStore


@dataclass(frozen=True, slots=True)
class GuaranteedBlock:
    index: int
    length: int

    def to_dict(self) -> dict[str, int]:
        return {"index": self.index, "length_bytes": self.length}


class GuaranteeManager:
    """Holds at most one active guarantee (per process, like the ledger)."""

    def __init__(
        self,
        *,
        ledger: EgressLedger,
        near_store: NearStore,
        manifest: BackupManifest,
    ) -> None:
        self._ledger = ledger
        self._near_store = near_store
        self._manifest = manifest
        self._restore_point: str | None = None
        # index -> length for blocks that still own a set-aside.
        self._blocks: dict[int, int] = {}
        # (restore point -> indices) whose guaranteed attempt was already
        # consumed.  The near store is never back-filled, so a successful
        # fetch leaves the block looking "missing" forever; remembering the
        # consumption is what keeps the promise to one chance per block.
        self._used: dict[str, set[int]] = {}

    @property
    def restore_point(self) -> str | None:
        return self._restore_point

    def retained_blocks(self) -> list[GuaranteedBlock]:
        return [
            GuaranteedBlock(index=index, length=length)
            for index, length in sorted(self._blocks.items())
        ]

    def retained_bytes(self) -> int:
        return sum(self._blocks.values())

    def has_retained(self, restore_point: str, index: int) -> bool:
        return self._restore_point == restore_point and index in self._blocks

    def has_used(self, restore_point: str, index: int) -> bool:
        return index in self._used.get(restore_point, ())

    def used_blocks(self, restore_point: str) -> list[int]:
        return sorted(self._used.get(restore_point, ()))

    def snapshot(self) -> dict[str, object]:
        blocks = self.retained_blocks()
        restore_point = self._restore_point
        return {
            "restore_point": restore_point,
            "blocks": [block.to_dict() for block in blocks],
            "retained_block_count": len(blocks),
            "retained_bytes": self.retained_bytes(),
            "used_blocks": (
                self.used_blocks(restore_point) if restore_point is not None else []
            ),
        }

    def mismatching_blocks(self, restore_point: str) -> list[GuaranteedBlock]:
        """Blocks of ``restore_point`` that do not verify in the near store.

        Candidates are purely a function of the manifest and the near store;
        blocks that already had (or are having) their chance are filtered out
        by :meth:`set_guarantee` via ``consumed_indices``.
        """
        point = self._manifest.require_restore_point(restore_point)
        missing: list[GuaranteedBlock] = []
        for index, spec in sorted(point.blocks.items()):
            if self._near_store.read_verified(restore_point, spec) is None:
                missing.append(GuaranteedBlock(index=index, length=spec.length))
        return missing

    def set_guarantee(
        self,
        restore_point: str,
        candidates: Iterable[GuaranteedBlock],
        *,
        consumed_indices: Iterable[int] = (),
    ) -> dict[str, object]:
        """Guarantee ``candidates`` for ``restore_point``.

        ``consumed_indices`` are blocks that already spent, or are already
        spending, their chance: they are never given a set-aside.  This covers
        an origin fetch already in flight when the guarantee takes effect (it
        already holds a shared reservation) as well as blocks whose guaranteed
        attempt was used earlier.  The near store is never back-filled, so a
        successful fetch leaves the block looking "missing" forever; keeping
        this record is what preserves the promise of one chance per block.

        Unused bytes of the current guarantee, if any, are offered back to the
        shared balance first; if the shared balance then cannot cover the whole
        new set of blocks, the previous guarantee is restored unchanged and
        ``GuaranteeUnfunded`` is raised.
        """
        consumed = set(consumed_indices) | self._used.get(restore_point, set())
        self._used.setdefault(restore_point, set()).update(consumed)
        wanted = [block for block in candidates if block.index not in consumed]
        previous_point = self._restore_point
        previous_blocks = dict(self._blocks)
        self.release()  # unused set-aside returns to the shared balance

        total = sum(block.length for block in wanted)
        if not self._ledger.hold_guarantee(total):
            if previous_point is not None and previous_blocks:
                # Releasing just freed those bytes, so this must succeed.
                if not self._ledger.hold_guarantee(
                    sum(previous_blocks.values())
                ):  # pragma: no cover - bookkeeping invariant
                    raise RuntimeError("failed to restore the previous guarantee")
                self._restore_point = previous_point
                self._blocks = previous_blocks
            raise GuaranteeUnfunded(
                f"shared balance cannot cover a {total}-byte guarantee for "
                f"{restore_point!r}",
                extra={
                    "restore_point": restore_point,
                    "required_bytes": total,
                    **self._ledger.snapshot().to_dict(),
                    "kept_previous": previous_point is not None,
                },
            )

        self._restore_point = restore_point
        self._blocks = {block.index: block.length for block in wanted}
        return {
            "action": "set",
            "previous_restore_point": previous_point,
            **self.snapshot(),
        }

    def clear(self) -> dict[str, object]:
        """Release the guarantee; unused set-aside returns to shared balance.

        Blocks that already spent their guaranteed attempt stay marked as used
        for that restore point, even though its guarantee is gone.  The near
        store is never back-filled, so without this a later guarantee for the
        same point would hand the same block another chance.
        """
        previous_point = self._restore_point
        released_blocks = len(self._blocks)
        held = self.retained_bytes()
        self.release()
        return {
            "action": "released",
            "previous_restore_point": previous_point,
            "released_block_count": released_blocks,
            "released_bytes": held,
            **self.snapshot(),
        }

    def release(self) -> int:
        """Drop the guarantee and return every still-held byte.  No I/O."""
        held = sum(self._blocks.values())
        if held:
            self._ledger.release_guarantee(held)
        self._restore_point = None
        self._blocks = {}
        return held

    def reserve_for(
        self, restore_point: str, index: int, amount: int
    ) -> int | None:
        """Reservation ticket for a guaranteed block's first fetch, else None.

        Consumes the block's set-aside, so only the first call succeeds.  The
        caller uses the returned ticket exactly like a shared reservation.
        """
        if not self.has_retained(restore_point, index):
            return None
        length = self._blocks.pop(index)
        ticket = self._ledger.reserve_guaranteed(length)
        if ticket is None:  # pragma: no cover - bookkeeping invariant
            self._blocks[index] = length
            return None
        self._used.setdefault(restore_point, set()).add(index)
        return ticket
