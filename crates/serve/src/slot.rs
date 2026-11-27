//! Per-slot ledger and state tracking.
//!
//! Each execution slot on the engine thread owns a token-id ledger recording what
//! tokens are currently held in the backend's state for that slot, plus the
//! currently active [`Turn`] if any. In E4 the ledger is cleared on
//! [`crate::seam::Keep::Nothing`]; in E5 it becomes the prefix-reuse seam.

use crate::turn::{Turn, TurnPhase};

/// Execution phase of one engine slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Slot holds no active request.
    Free,
    /// Active request is still prefilling prompt chunks.
    Prefilling,
    /// Active request is decoding output tokens.
    Decoding,
}

/// One execution slot on the engine thread.
pub struct Slot {
    id: usize,
    /// Token ids currently held in this slot's backend state (E5 prefix-ledger seam).
    ledger: Vec<u32>,
    /// Active turn currently occupying this slot, if any.
    turn: Option<Turn>,
}

impl Slot {
    /// Create a fresh, empty slot with index `id`.
    pub fn new(id: usize) -> Self {
        Self {
            id,
            ledger: Vec::new(),
            turn: None,
        }
    }

    /// Slot index in `0..core.info().slots`.
    pub fn id(&self) -> usize {
        self.id
    }

    /// True iff no active request is currently assigned to this slot.
    pub fn is_free(&self) -> bool {
        self.turn.is_none()
    }

    /// Current execution phase of this slot.
    pub fn phase(&self) -> SlotState {
        match &self.turn {
            None => SlotState::Free,
            Some(turn) => match turn.phase() {
                TurnPhase::Prefilling => SlotState::Prefilling,
                TurnPhase::Decoding => SlotState::Decoding,
            },
        }
    }

    /// Number of tokens currently recorded in this slot's ledger.
    pub fn held_len(&self) -> u64 {
        self.ledger.len() as u64
    }

    /// Read-only view of the token ids held in this slot's state.
    pub fn ledger(&self) -> &[u32] {
        &self.ledger
    }

    /// Append a slice of fed tokens (prefill chunk or decoded run) to the ledger.
    pub fn push_ledger_slice(&mut self, ids: &[u32]) {
        self.ledger.extend_from_slice(ids);
    }

    /// Append a single fed token id to the ledger.
    pub fn push_ledger_token(&mut self, id: u32) {
        self.ledger.push(id);
    }

    /// Borrow the active turn, if any.
    pub fn turn(&self) -> Option<&Turn> {
        self.turn.as_ref()
    }

    /// Mutably borrow the active turn, if any.
    pub fn turn_mut(&mut self) -> Option<&mut Turn> {
        self.turn.as_mut()
    }

    /// Assign a new active turn to this slot, initializing the ledger with the
    /// leading prompt tokens already restored by `Core::begin` (empty in E4).
    pub fn assign(&mut self, turn: Turn, cached_prefix: &[u32]) {
        self.ledger.clear();
        self.ledger.extend_from_slice(cached_prefix);
        self.turn = Some(turn);
    }

    /// Remove and return the active turn without clearing the ledger.
    pub fn take_turn(&mut self) -> Option<Turn> {
        self.turn.take()
    }

    /// Release the slot completely (E4 `Keep::Nothing`): drops any active turn
    /// and clears the prefix ledger.
    pub fn reset(&mut self) {
        self.turn = None;
        self.ledger.clear();
    }

    /// Release the active turn while keeping the ledger intact for prefix reuse
    /// (E5 `Keep::Prefix`).
    pub fn release_keeping_prefix(&mut self) {
        self.turn = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_lifecycle_and_ledger() {
        let mut slot = Slot::new(2);
        assert_eq!(slot.id(), 2);
        assert!(slot.is_free());
        assert_eq!(slot.phase(), SlotState::Free);
        assert_eq!(slot.held_len(), 0);
        assert!(slot.ledger().is_empty());

        slot.push_ledger_slice(&[10, 20, 30]);
        slot.push_ledger_token(40);
        assert_eq!(slot.held_len(), 4);
        assert_eq!(slot.ledger(), &[10, 20, 30, 40]);

        slot.release_keeping_prefix();
        assert_eq!(slot.ledger(), &[10, 20, 30, 40]);

        slot.reset();
        assert!(slot.is_free());
        assert_eq!(slot.held_len(), 0);
        assert!(slot.ledger().is_empty());
    }
}
