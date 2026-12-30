# Paramend documentation site

Static, offline-openable HTML documentation for Paramend v0.1.0. Open
[`index.html`](index.html) directly from the product tree or an extracted
source archive; no server, build step or network request is required.

## Layout

| Path | Contents |
|---|---|
| [`index.html`](index.html) | Overview, two documentation tracks, status snapshot, measured example and offline notes |
| [`quickstart.html`](quickstart.html), [`developer-journey.html`](developer-journey.html), [`training.html`](training.html) | Build-to-deployment workflow pages |
| [`deployment.html`](deployment.html), [`compact.html`](compact.html), [`python-interop.html`](python-interop.html) | Deployment, compact archive and Python boundary pages |
| [`ocr.html`](ocr.html), [`specialists.html`](specialists.html), [`complete-perception.html`](complete-perception.html) | Capability pages |
| [`limitations.html`](limitations.html) | Known limitations and measured boundaries |
| [`reference/`](reference/status.html) | Status and claims, architecture, module contract, API, dependencies, provenance and FAQ |
| [`agents/consumer.html`](agents/consumer.html), [`agents/contributor.html`](agents/contributor.html) | HTML agent routes; canonical markdown briefs live at [`../agents/consumer.md`](../agents/consumer.md) and [`../agents/contributor.md`](../agents/contributor.md) |
| [`assets/site.css`](assets/site.css), [`assets/site.js`](assets/site.js), [`assets/mark.svg`](assets/mark.svg) | Original site styles, progressive enhancement and mark |
| [`manifest.json`](manifest.json) | Site identity, route/content map, claim route, asset inventory and per-file SHA-256 hashes (manifest itself excluded) |

## Offline and accessibility behaviour

- All content and navigation are static HTML and work with JavaScript disabled.
- With JavaScript disabled or `prefers-reduced-motion: reduce`, every page renders the full content and diagrams without animation; CSS transitions are also suppressed under reduced motion.
- The site uses system fonts and local assets. It makes no network requests.
- Semantic page landmarks, a skip link, one `h1` per page, ordered headings, labelled navigation, table headers, visible `:focus-visible` outlines and light-palette contrast are checked before release.
- Code blocks are keyboard-scrollable and get a copy button only when JavaScript is available; the button is not required to read or select code.

## Content and claim policy

The site documents observed interfaces, commands and measured results from the
product docs and release records. It uses four labels — Tested on,
Experimental, Not tested and Known issue — and keeps scope, host limits and
representation-specific results separate on
[`reference/status.html`](reference/status.html). Working notes, private paths,
internal chronology and unexecuted commands are not part of these pages.

Only the rendered product tree is shipped; the generator used to assemble the
pages stayed in staging. The manifest binds the exact static bytes for release
review. If pages change, regenerate hashes and the manifest, then re-run the
product terminology, candidate-link, release-safety and release-rule checks.
