# Planner build spec (demo)

## Storage
Every localStorage key starts with the prefix lumen_ followed by the product slug, for example lumen_budget_income.
Backups are exported as CSV with a schema version column, and a restore replaces all data after a confirmation.

## Quality gates
- Zero network requests at runtime: no CDN, no fonts, no analytics.
- Works in light and dark mode, and on a 360 pixel wide phone without horizontal scrolling.
- Zero console errors on load and after every interaction in the smoke test.

## Build order
Build the data layer and its tests first. Draw the interface only after the numbers are right.
