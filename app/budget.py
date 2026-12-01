"""Egress budget ledger shared by every restore request.

The budget is measured in bytes.  A block may only be fetched from the offsite
origin when the *whole* block fits in the remaining balance.  Bytes that were
reserved for a fetch and then not delivered (validation failure, short read,
failed request, client disconnect) are returned to the ledger; bytes that were
actually read from the origin are charged even if the client never receives
them.

The ledger also owns the *guarantee* account.  A guarantee (created through the
``/guarantee`` API) sets aside one whole block of quota per near-missing block
of a restore point.  Guaranteed bytes are still "reserved": they are not part
of the shared balance, so ordinary fetches cannot eat them.  When a guaranteed
block is fetched for the first time its reserved amount moves from the
guarantee account into the ordinary reservation and is settled exactly like any
other transfer; whatever is not charged flows back into the shared balance.
Releasing or switching a guarantee returns the still-unused part to the shared
balance.

Ledger methods are deliberately synchronous.  The restore API is asyncio and
single-threaded, so a coroutine cannot be pre-empted between two plain method
calls: ``reserve`` is atomic with respect to every other request without an
``asyncio.Lock``.  Keeping settlement synchronous also makes it impossible for
task cancellation to skip a refund (there is no ``await`` to be interrupted).
The quota is therefore per process; run one API worker per container.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    limit_bytes: int
    used_bytes: int
    reserved_bytes: int
    guaranteed_bytes: int = 0

    @property
    def remaining_bytes(self) -> int:
        return max(
            0,
            self.limit_bytes
            - self.used_bytes
            - self.reserved_bytes
            - self.guaranteed_bytes,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "limit_bytes": self.limit_bytes,
            "used_bytes": self.used_bytes,
            "reserved_bytes": self.reserved_bytes,
            "guaranteed_bytes": self.guaranteed_bytes,
            "remaining_bytes": self.remaining_bytes,
        }


class EgressLedger:
    """A single, process-wide egress quota plus its guarantee account."""

    def __init__(self, limit_bytes: int) -> None:
        if limit_bytes < 0:
            raise ValueError("limit_bytes must be >= 0")
        self._limit = limit_bytes
        self._used = 0
        self._reserved = 0
        self._guaranteed = 0
        self._next_ticket = 1

    @property
    def limit_bytes(self) -> int:
        return self._limit

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            limit_bytes=self._limit,
            used_bytes=self._used,
            reserved_bytes=self._reserved,
            guaranteed_bytes=self._guaranteed,
        )

    @property
    def remaining_bytes(self) -> int:
        """Bytes the shared balance can still promise to a fresh fetch."""
        return max(0, self._limit - self._used - self._reserved - self._guaranteed)

    @property
    def guaranteed_bytes(self) -> int:
        return self._guaranteed

    def can_afford(self, amount: int) -> bool:
        return amount >= 0 and amount <= self.remaining_bytes

    def _issue_ticket(self) -> int:
        ticket = self._next_ticket
        self._next_ticket += 1
        return ticket

    def reserve(self, amount: int) -> int | None:
        """Reserve ``amount`` bytes from the shared balance atomically.

        Returns a ticket id, or ``None`` when the balance (excluding anything
        already set aside for a guarantee) cannot cover a whole block.
        Concurrent callers can never over-commit the quota.
        """
        if amount < 0:
            raise ValueError("amount must be >= 0")
        if amount > self._limit - self._used - self._reserved - self._guaranteed:
            return None
        self._reserved += amount
        return self._issue_ticket()

    def settle(self, ticket: int, amount: int, *, charged_bytes: int) -> None:
        """Release a reservation, charging only ``charged_bytes`` to usage.

        The unused part of the reservation always becomes shared balance again.
        In particular the leftover of a guarantee's set-aside is *not* re-held
        for the block: the guarantee funded one attempt, and that attempt has
        now been used.
        """
        if amount < 0:
            raise ValueError("amount must be >= 0")
        if charged_bytes < 0 or charged_bytes > amount:
            raise ValueError("charged_bytes must be within [0, amount]")
        if amount > self._reserved:
            raise RuntimeError("settling more bytes than are reserved")
        self._reserved -= amount
        self._used += charged_bytes

    def refund(self, ticket: int, amount: int) -> None:
        """Release a reservation without charging anything."""
        self.settle(ticket, amount, charged_bytes=0)

    # -- guarantee account -------------------------------------------------

    def hold_guarantee(self, amount: int) -> bool:
        """Move ``amount`` from the shared balance into the guarantee account.

        Returns ``False`` (and changes nothing) when the shared balance cannot
        cover it, so a caller can never over-commit either account.
        """
        if amount < 0:
            raise ValueError("amount must be >= 0")
        if amount > self._limit - self._used - self._reserved - self._guaranteed:
            return False
        self._guaranteed += amount
        return True

    def release_guarantee(self, amount: int) -> None:
        """Return unused guaranteed bytes to the shared balance."""
        if amount < 0:
            raise ValueError("amount must be >= 0")
        if amount > self._guaranteed:
            raise RuntimeError("releasing more bytes than are guaranteed")
        self._guaranteed -= amount

    def reserve_guaranteed(self, amount: int) -> int | None:
        """Turn guaranteed bytes into an ordinary reservation (one shot).

        Used when a protected block starts its first origin fetch.  The amount
        is no longer part of the guarantee; on settlement the unused remainder
        simply becomes shared balance again.
        """
        if amount < 0:
            raise ValueError("amount must be >= 0")
        if amount > self._guaranteed:
            return None
        self._guaranteed -= amount
        self._reserved += amount
        return self._issue_ticket()
