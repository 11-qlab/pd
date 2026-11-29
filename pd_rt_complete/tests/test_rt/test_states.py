import pytest
from purediscover_rt.rt_candidates import canonical_candidates
from purediscover_rt.rt_states import StateMachine,ResearchState,TransitionError

def test_state_requires_evidence():
    m=StateMachine(canonical_candidates()[0])
    with pytest.raises(TransitionError): m.advance(ResearchState.S1_BASELINE)

def test_nonadjacent_transition_rejected():
    m=StateMachine(canonical_candidates()[0])
    with pytest.raises(TransitionError): m.advance(ResearchState.S3_CANDIDATE)
