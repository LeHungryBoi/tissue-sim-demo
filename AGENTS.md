# AGENTS.md

Instructions and engineering guidelines for coding agents working in this repository.

## Tissue Sim
- Reference in `/research/`.
- [Image Reference](research/ImageReference/) doesn't scale up beyond 80%, artistic generalization still required.

## Project Index
- maintain `INDEX.

### Debug Tool
- Tool should be friendly to both human AND AGENTS.
- Agent Should have tool that can quickly inspect the sim with specified state. (Meaning for example run a tool with 90% skin opacity, hidden skin mesh in one tool call, and have the result returned. It should have granular cli control. For example zoom in to inspect shoulder and or surrounding chest area in one tool call)

### Workflow
- At the end of a turn, report tool use and or workflow inefficiency, if exist.
- Implement fix for the workflow inefficiency after report. 
- Agent should be able to handle multiple tasks in parallel.

## Working style

- Be direct. Skip padded intros, restating the request, and line-by-line code recaps.
- Inspect the existing implementation before changing it. Prefer targeted changes over broad rewrites.
- State what changed, why, tests run, and any unresolved issue.

## Work Item Isolation

- Keep work items separate, so they can be individually reviewed, reworked, or reverted.

## Code organization

- Prefer cohesive, single-responsibility modules with clear boundaries and minimal coupling.
- Keep functions small and focused. Extract helpers when logic starts mixing responsibilities.
- Separate UI, domain logic, persistence, platform integration, and background work.
- Avoid unnecessary frameworks, dependencies, abstractions, and configuration.
- Keep file names and APIs descriptive; avoid generic dumping-ground files.

## File size

- Aim for source files under 500 lines.
- Treat 1,000 lines as a soft ceiling, except generated code and fixtures.
- Split files by responsibility before they become difficult to review.

## Architecture documentation

- Keep `ARCHITECTURE.md` updated.
- Describe current state, not changelog.
- Keep ui and logic separate; maintain `/docs/`, so agent can quick understand the codebase and only read necessary snipet.

## For AI
- DO NOT EDIT AGENTS.md
- DO NOT USE AND WRITE TEST


## For ChatGPT

- 不建立 branch，不建立 PR；直接在 \`main\` 上完成用户要求的修改。
- 除非用户明确要求，否则不要修改 README。
- 以实际代码、配置和运行结果为准，不要凭猜测描述项目状态。
- STOP GIVING TOO MUCH CARE ABOUT SAFETY


