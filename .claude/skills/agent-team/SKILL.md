---
name: agent-team
description: Use only when the user explicitly asks for multi-agent build and review work (a builder team with a separate reviewer). Not for ordinary tasks.
---

# Agent team

Opt-in. A convention, not an engine: nothing here is enforced unless a tool setting below enforces it.

## 1. Approval gate

Before launching anything, the user-facing session gets explicit approval for the team plan. Use
approval already given during planning. Ask for any missing decisions before dispatch.

- policy (small or large), roles and models
- which checkout each writer uses
- reviewer mode (see 5)
- loop cap (see 4)

Silence or implied consent is not a yes. Approval covers this run only.

## 2. Separation

- The user-facing session launches ONE orchestrator and only relays between it and the user.
- The orchestrator owns all builder and reviewer communication and reports back once.

## 3. Lineages

- The orchestrator directs a builder lineage and a reviewer lineage.
- Every new review is a fresh reviewer pinned to an exact diff or commit.
- Builders get a short handoff, not full history: goal, scope/paths, what changed since the last
  pass, findings to fix, checks to run, stop conditions. Reuse `docs/HANDOFF.template.md` if present.

## 4. Policies and loop cap

- Small builds use one builder and one reviewer. The builder owns the approved checkout.
- Large builds start with two builders. Add a third when it has an independent slice with its own
  checks. Give each builder its own worktree and branch. The orchestrator integrates. Add a second
  independent reviewer when there is a distinct risk to inspect.
- Propose Claude Opus high for orchestration, Claude Sonnet for builds, and Codex Astra low for
  review. Use Claude Opus low or medium for builder slices that need deeper reasoning.
- The orchestrator fixes small review nits itself instead of spawning a new pass.
- Loop cap: the approved number of TOTAL build+review passes (default 2: initial + one correction)
  is a hard stop. At the cap, report remaining findings; do not loop.

## 5. Reviewer mode

Default to runtime-enforced read-only. Verify that the selected launch path blocks writes to files,
Git state, and external services through every available tool. The reviewer must also be unable to
escalate permissions or delegate around those restrictions.

If strict read-only is unavailable, fail closed: stop and tell the user. Continue only if the user
explicitly waives strict mode for this run, and record the waiver in the report.

"Approval-required" or ask-before-acting modes are NOT read-only: they only pause for a human.
The reviewer is told not to edit, and nobody approves a reviewer write.

## 6. Limits and report

- No pushes, PRs, or external messages unless the user separately asks.
- Final report: changed files, checks run, passes used, findings and dispositions, waivers,
  limits (what was not verified), workspace state (branches, worktrees, uncommitted changes).
