# Domain-Agnostic Reproducible Synthesis Makefile (synthesis-exoskeleton)
#
# Copy into any project workspace and adjust paths as needed.
# Recomputes every synthesis artifact cleanly from scratch when new studies arrive:
#   make release         -> audit -> validate -> charts -> publish (--strict-quarantine --docx) -> bundle (.zip)
#   make review-prompts  -> emit all 4 Phase-1 orthogonal review lenses + Phase-2 editorial_polish prompt
#   make diff PREV=...   -> inspect exactly what changed since the prior release snapshot

EXO         ?= exo
VERSION     ?= v1
LEDGER      ?= ledger
OUT_DIR     ?= derived
AUDIT_JSON  ?= $(OUT_DIR)/studies_audit_$(VERSION).json
SNAPSHOT    ?= $(OUT_DIR)/snapshot_$(VERSION).json
BRIEF_STEM  ?= READOUT_BRIEF_$(VERSION)
BRIEF_MD    ?= $(OUT_DIR)/$(BRIEF_STEM).md
PACKET_DIR  ?= releases/packet_$(VERSION)
BUNDLE_DIR  ?= releases/Inspectable_Bundle_$(VERSION)
BUNDLE_ZIP  ?= $(BUNDLE_DIR).zip
PROMPTS_DIR ?= $(OUT_DIR)/review_prompts_$(VERSION)
REFS_CACHE  ?= $(OUT_DIR)/refs_cache.json

.PHONY: help audit validate outline verify-refs verify-bundle diff charts publish bundle review-prompts release

help:
	@echo "Reproducible Synthesis DAG (VERSION=$(VERSION)):"
	@echo "  make audit           - Audit all studies registered in $(LEDGER)/studies.yaml"
	@echo "  make validate        - Validate $(LEDGER)/ schema and export $(SNAPSHOT)"
	@echo "  make outline         - Audit $(LEDGER)/questions.yaml (DAG, strength, orphans) -> ARGUMENT_OUTLINE.md"
	@echo "  make verify-refs     - Lint numbered references, DOIs (Crossref), PMIDs (PubMed) & Retraction Watch"
	@echo "  make verify-bundle   - Verify every file inside $(BUNDLE_DIR) matches its frozen SHA-256 MANIFEST"
	@echo "  make diff PREV=...   - Show ledger & claim changes vs. a prior snapshot JSON"
	@echo "  make charts          - Render 300-DPI standard + bespoke figures"
	@echo "  make publish         - Compile Evidence Packets, check strict quarantine, build .docx"
	@echo "  make bundle          - Package fail-closed hygiene-audited inspectable bundle + .zip"
	@echo "  make review-prompts  - Emit all 4 Phase-1 orthogonal prompts + Phase-2 editorial_polish"
	@echo "  make release         - Full deterministic rebuild: audit -> validate -> charts -> publish -> bundle"

audit:
	$(EXO) audit $(LEDGER)/studies.yaml -o $(AUDIT_JSON)

validate:
	$(EXO) validate $(LEDGER) --studies-audit $(AUDIT_JSON) --snapshot-out $(SNAPSHOT)

outline:
	$(EXO) outline $(LEDGER) $(LEDGER)/questions.yaml --studies-audit $(AUDIT_JSON) -o $(OUT_DIR)/ARGUMENT_OUTLINE_$(VERSION).md --strict-orphans

verify-refs:
	$(EXO) verify-refs $(BRIEF_MD) --cache $(REFS_CACHE) --check-retractions --rw-cache $(OUT_DIR)/retraction_watch.csv

verify-bundle:
	$(EXO) verify-bundle $(BUNDLE_DIR)

diff:
	@test -n "$(PREV)" || (echo "Usage: make diff PREV=derived/snapshot_v0.json" && exit 1)
	$(EXO) diff $(PREV) $(SNAPSHOT)

charts:
	$(EXO) charts $(PACKET_DIR)/figures \
		--studies-audit $(AUDIT_JSON) \
		--chart-specs $(LEDGER)/chart_specs.yaml \
		--ledger $(LEDGER)

publish:
	$(EXO) publish $(LEDGER) $(PACKET_DIR) \
		--brief-md $(BRIEF_MD) \
		--studies-audit $(AUDIT_JSON) \
		--narrative $(LEDGER)/narrative.yaml \
		--figures-dir $(PACKET_DIR)/figures \
		--brief-stem $(BRIEF_STEM) \
		--strict-quarantine \
		--docx

bundle:
	$(EXO) bundle $(LEDGER) $(BUNDLE_DIR) \
		--packet-dir $(PACKET_DIR) \
		--studies-audit $(AUDIT_JSON) \
		--brief-stem $(BRIEF_STEM) \
		--version-label $(VERSION) \
		--zip-out $(BUNDLE_ZIP)

review-prompts:
	mkdir -p $(PROMPTS_DIR)
	$(EXO) review $(BRIEF_MD) --lens all --bundle $(BUNDLE_DIR) --prompt-out $(PROMPTS_DIR)
	$(EXO) review $(BRIEF_MD) --lens editorial_polish --bundle $(BUNDLE_DIR) --prompt-out $(PROMPTS_DIR)/editorial_polish.md

release: audit validate charts publish bundle
	@echo "[release] Rebuilt $(PACKET_DIR)/$(BRIEF_STEM).docx and $(BUNDLE_ZIP)"
