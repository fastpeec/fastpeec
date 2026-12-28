# Fast-PEEC Licensing & Evaluation Status

Fast-PEEC v0.1 is currently in **free public evaluation** under the **GNU Affero General Public License v3.0 (AGPL-3.0-only)** — see [`LICENSE`](LICENSE) for the complete license text.

## Current Stage (v0.1 Public Evaluation)
- **No commercial checkout, subscription, or paid pilot is open yet.**
- Pricing, commercial terms, and enterprise features have **not** been finalized and will only be defined after gathering real-world user feedback from the public evaluation.
- You can download, run, modify, and benchmark Fast-PEEC v0.1 free of charge under AGPLv3.

## What AGPLv3 Actually Requires (Plain-Language Summary — Not Legal Advice)
- **Internal private use**: Running an unmodified (or privately modified, non-distributed) copy internally on your own machine does **not** by itself require publishing your layouts or proprietary designs.
- **When AGPLv3 copyleft triggers**:
  1. If you **distribute** Fast-PEEC or a derivative work containing Fast-PEEC to third parties, you must make the corresponding source code available under AGPLv3.
  2. If you **modify** Fast-PEEC and allow users to interact with it remotely over a computer network (e.g., a hosted SaaS/API/agent service), AGPLv3 Section 13 requires offering the Corresponding Source of the modified version to those network users.
- The exact legal terms are solely those in [`LICENSE`](LICENSE).

## Future Commercial / Proprietary Licensing Inquiries
If you are evaluating Fast-PEEC for integration into a closed-source EDA product, a distributed commercial tool, or a hosted commercial AI-EDA service and want to discuss non-AGPL licensing or missing capabilities (such as additional PDK stackup parsers or non-Linux platform wheels), please open a GitHub issue or contact the author at:
- **Contact**: `<AUTHOR_EMAIL_PLACEHOLDER>` *(to be populated before public repository release)*

> **Currently NOT included in v0.1** (do not assume availability): native `.proc`/`.itf`/`.ltd` foundry parser, Windows/macOS prebuilt wheels, SLA/enterprise support, or source escrow.

## Disclaimer & Scope of Use (AS-IS, Pre-Sign-Off Only)
Fast-PEEC is provided **"AS IS" WITHOUT WARRANTY OF ANY KIND**, as stated in Sections 15–16 of the GNU AGPLv3. Fast-PEEC is a **quasistatic pre-screening and rapid iteration tool**, **not** a foundry-qualified tape-out sign-off solver. Users remain solely responsible for verifying all final layouts with their foundry-qualified sign-off EM flow (e.g., EMX, HFSS, RFPro, RaptorX, or OpenEMS) and for all design/tape-out decisions.
