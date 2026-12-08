# Dashboard frontend

Use Node 22 and run `npm ci` in this directory. Run `npm run dev` with the
dashboard API running locally. Build the live dashboard with `npm run build`.
For a static build, set `PFAS_DATA_MODE=snapshot` and publish the exported
`snapshot/` directory alongside the Vite output. The production build uses
relative asset URLs.

## Routes and feature state

Add routes to `src/app/router.tsx`. Use TanStack Router links and navigation
for new destinations, validate route search parameters at the route, and lazy
import page components. Hash history lets direct links work on a static server.
The legacy alias handling serves existing bookmarks. Keep candidate selection
and applied filters in the shell’s session state so they survive route changes.
Keep ephemeral controls and draft inputs inside their feature.

Place feature code next to its page as it is moved from the older flat layout.
Extract components around independent responsibilities such as a figure,
workflow review, or table. Keep scientific inputs, validation, results, and
provenance tied to the backend response. Put shared presentation helpers in a
shared module only when multiple features use them.

## Reads, mutations, and contracts

`src/api/transport.ts` owns the HTTP transport. `src/api/snapshot.ts` loads
versioned sections and supports old aggregate snapshots. `src/readModel.ts`
shares the read path across both builds, using TanStack Query for cache,
cancellation, and polling. Resource paths identify dashboard reads. Include
resource inputs such as pagination or filters in the key. The existing
`useRead` adapter accepts revision-driven refreshes for older callers.
Prefer explicit invalidation for new mutations. For new live-only queries,
use TanStack Query directly when the snapshot adapter does not apply.

Use `useMutation` for writes and invalidate the affected queries after
success. For workflows, keep draft, review, and confirmation distinct.
Confirm using the reviewed preview ID and keep automatic submission retries
disabled. The backend owns job orchestration, receipt recovery, and chemistry
validation.

Use `components` or `paths` from `src/api/generated.ts` for documented
contracts. Keep published snapshot adapters and legacy wire types explicit.
When documenting a new endpoint, describe the JSON body in FastAPI and
preserve conditional response headers and status codes. Regenerate from the
repository root with the dashboard Python dependencies installed:

```sh
python -m dashboard.app.openapi > /tmp/pfas-dashboard-openapi.json
npm exec --prefix web/frontend -- openapi-typescript /tmp/pfas-dashboard-openapi.json -o web/frontend/src/api/generated.ts
npm exec --prefix web/frontend -- prettier --write web/frontend/src/api/generated.ts
```

## Styles and accessible controls

Define semantic colors in `src/styles/tokens.css`. Use feature CSS Modules
for new feature-specific rules and leave shared document, layout, and
control styles in the global stylesheet. Light, System, and Dark apply
through the root theme. Give existing scientific images a light surface.
Keep AG Grid in the lazy Rows chunk and map its theme to the design tokens.

A disabled method should remain visible with a reason supplied by the
capabilities endpoint. Use the Environment disclosure and deep-link pattern
for keyboard and touch access. Put links in the disclosure content so users
can focus and activate them.
