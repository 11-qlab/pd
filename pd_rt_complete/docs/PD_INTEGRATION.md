# PD integration

RT is isolated and does not modify the existing physics discovery grammar.

At the application boundary, route domains analytic/prime/spectral/formal to
`purediscover_rt.discover_rt(RTProblem(domain=..., target=...))`; send other
domains to the existing PD orchestrator.

Suggested future adapter protocol:
- discover(problem) -> CandidateSet
- validate(candidate, policy) -> ValidationReport
- falsify(candidate, datasets) -> FalsificationReport
- formalize(candidate, environment) -> ProofBuild
- audit(proof_build, policy) -> AuditReport

Persist input hashes, code revision, dependency versions, precision and seeds.
