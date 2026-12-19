# Business decision log

Append-only. A change adds a new entry that supersedes the old one.

## BD-001 - 2026-12-12 - First release includes all six framework parts
- Decision: The first framework release includes Documents, Vision, Voice, Knowledge, Policy and the optional LangGraph kit.
- Options: (a) all six parts (b) Documents, Vision and Policy first, the rest in release two (recommended)
- Decided by: captain (via firstmate) - "include all 6 parts" | phase 3, node G-1
- Why: Captain's scope call; recommendation for a smaller first set not taken.
- Affects: BR scope, all UAT sections
- Status: active

## BD-002 - 2026-12-12 - Proof product for each framework part
- Decision: Documents: Banking (bank statement) and Shop Invoice (shop invoice). Vision: Handwritten Register (photo of a handwritten savings register). Voice: Kannada Call (a phone call). Knowledge: Volunteer Guide (guide answers with source). Policy and the LangGraph kit: Banking. Family Records in a later release.
- Options: (a) the recommended mapping (b) another mapping
- Decided by: captain (via firstmate) - "yes" | phase 3, node G-2
- Why: Each product already has this need in its code or plans; one product per part keeps the first proof small.
- Affects: UAT sections per part; Family Records out of scope for this release
- Status: active

## BD-003 - 2026-12-12 - Definition of done for each framework part
- Decision: A part is done when its proof product runs it end to end locally on synthetic data, each result shows its source, the policy check stops data before a not-allowed outside service, and automated tests pass. No real customer data, no paid AI services (0 rupees). Going live with real users is a later decision per product.
- Options: (a) working locally with synthetic data (recommended) (b) running live with real users
- Decided by: captain (via firstmate) - "local is working with synthetic data" | phase 3, node G-3
- Why: Keeps the 0-rupee and no-real-data rules and gives a check a business person can watch.
- Affects: all AC and UAT rows
- Status: active

## BD-004 - 2026-12-12 - Where LangChain, LangGraph and Pipecat are used
- Decision: Use LangChain for all model calls and provider switching in every part. Use LangGraph through one shared kit for every long job (steps, retries, waits for a person, resume after restart). A direct call goes through LangChain without LangGraph. Use Pipecat only for live call audio. Open follow-up: when to skip LangChain and call a provider directly (P-7).
- Options: (a) LangGraph inside every part (b) one shared kit for long jobs, LangChain for all model calls (proposed by firstmate after C-2)
- Decided by: captain (via firstmate) - "yes So yes but are there cases where we want to override LangChain also and do pure vanilla calls? That's the only other thing." | phase 3, node G-3b (captain input C-1, C-2)
- Why: Do not rebuild what LangChain and LangGraph already do, and keep a direct call when a long job is not needed.
- Affects: reuse-or-build requirement; LangGraph-use requirement; all parts
- Status: active

## BD-005 - 2026-12-12 - When a part may skip LangChain
- Decision: Every call to a general AI model goes through LangChain by default. Special services that are not general AI models (OCR, PDF readers, speech, telephone) use a direct adapter. A general AI model may skip LangChain only when LangChain lacks a needed feature or is too slow, and the reason is recorded. All adapters return the same aifw result and pass the same evidence check and policy check.
- Options: (a) the rule firstmate proposed (b) another rule
- Decided by: captain (via firstmate) - "yes yes" | phase 3, node C-3 (follow-up to G-3b, P-7)
- Why: Reuse LangChain for model calls while allowing direct adapters where LangChain does not fit, with a recorded reason.
- Affects: reuse-or-build requirement; P-7
- Status: active

## BD-006 - 2026-12-12 - Every answer shows where it came from
- Decision: Vision shows the page or the area of the photo. Voice shows the moment in the call. Knowledge shows the approved document and passage, and says it does not know when no approved document has the answer. Documents already shows document, page and exact words.
- Options: (a) yes, every part (recommended) (b) Documents only
- Decided by: captain (via firstmate) - "yes" | phase 3, node G-4
- Why: Same rule as the approved Documents slice; an unsourced health answer is a risk.
- Affects: evidence requirement; AC and UAT rows for Vision, Voice, Knowledge
- Status: active

## BD-007 - 2026-12-12 - Goal is the framework; use cases are very simple prototypes
- Decision: The goal is to get the framework right. Each consumer use case is a very simple prototype on made-up data; not every product needs to be present. Amends BD-002 and BD-003.
- Options: (a) simple prototypes prove the framework (b) each product integrates the framework
- Decided by: captain (via firstmate) - "The goal of this exercise, again, is to get the framework right and each of these use cases can be very simple prototypes. I'm not even looking for each of them to be present." | phase 3, node C-4 (with G-5)
- Why: Captain's scope clarification.
- Affects: BD-002, BD-003, all UAT rows
- Status: amends BD-002, BD-003

## BD-008 - 2026-12-12 - Languages for the first release
- Decision: English and Tamil; Kannada for the Voice part (provisional until firstmate confirms the dictated word). Only as far as the framework is affected.
- Options: (a) English, Tamil and Tamil-English mix (recommended) (b) English and Tamil, plus Kannada for Voice
- Decided by: captain (via firstmate) - "This language question: if it's relevant to the framework, then English and Tamil is good enough. For Kannada Call, the wise agent is doing Canada." | phase 3, node G-5
- Why: Captain's call; Kannada reading of 'Canada' supported by the Kannada call product app.py:31 and ai_engine.py:51.
- Affects: language requirement; Voice and Vision UAT rows
- Status: active

## BD-009 - 2026-12-12 - Languages confirmed
- Decision: English and Tamil for the framework; Kannada for the Voice part (Kannada Call). Confirmed.
- Options: (a) confirm Kannada (b) other
- Decided by: captain (via firstmate) - "yes" | phase 3, node G-5 (firstmate inbox 012)
- Why: 'Canada' was dictation for Kannada.
- Affects: language requirement
- Status: supersedes BD-008

## BD-010 - 2026-12-12 - Framework does not keep customer content
- Decision: The framework hands every result back to the product; the product decides what to keep and for how long. The framework's own records hold only times, counts, costs and reason codes, never photos, recordings or text.
- Options: (a) hand results back only (recommended) (b) framework keeps content
- Decided by: captain (via firstmate) - "yes" | phase 3, node G-6
- Why: Each product owns keep-and-delete rules; statements and health questions are sensitive.
- Affects: privacy requirement; UAT rows on records
- Status: active

## BD-011 - 2026-12-12 - Cost per product and spending limit are nice to have
- Decision: Recording AI cost per product and a monthly spending limit per product are 'should' (nice to have), not 'must', in the first release.
- Options: (a) must, both (recommended) (b) nice to have
- Decided by: captain (via firstmate) - "nice to have capability" | phase 3, node G-7
- Why: Captain's priority call.
- Affects: BR for cost; its AC and UAT rows marked should
- Status: active

## BD-012 - 2026-12-12 - Effort targets for the framework
- Decision: A developer with an AI coding agent adds a new document type (its fields, its checks and one made-up sample) in one working day, with no change to the framework itself. Changing a part to a different AI provider needs only a setting change, no code change.
- Options: (a) both targets (recommended) (b) other targets
- Decided by: captain (via firstmate) - "yes" | phase 3, node G-8
- Why: Answers the 'reinventing the wheel' concern: new uses and provider changes must be cheap.
- Affects: BR-25, AC-25.1, AC-21.1, UAT-25.1, UAT-21.1
- Status: active

## BD-013 - 2026-12-12 - Gate 0 approved: aifw framework business brief
- Decision: Business brief docs/business/brief.md at commit df80348, sha256 fab3f70e5fae948bf7c9c6b16b7f55ff22e7e73e02dfe22e060a7aa830862389, approved. 25 requirements; BR-24 (cost per product and spending limit) is a should item. Prototype and video answer still open.
- Options: (a) approve (recommended) (b) change (c) park
- Decided by: captain (via firstmate) - "approved" | Gate 0 (S0), firstmate inbox 016
- Why: Brief matches the business grill; a yes starts technical design only, not building.
- Affects: all BR, AC, UAT; next: phase 5 technical design in a separate dispatch
- Status: active

## BD-014 - 2026-12-12 - No prototype or video before technical design
- Decision: Skip the clickable prototype and walkthrough video; go to technical design.
- Options: (a) skip (recommended) (b) prototype and video first
- Decided by: captain (via firstmate) - "skip" | Gate 0 (S0) second part, firstmate inbox 017
- Why: The framework has no screens; scenarios can be checked by hand.
- Affects: phase 3P skipped
- Status: active

## BD-015 - 2026-12-12 - Knowledge uses LangChain; free-tier model routes by setting
- Decision: Knowledge reuses LangChain. A product can choose a free-tier model route as a setting (Cloudflare Workers AI via langchain-cloudflare; Vercel AI Gateway via langchain-openai base_url), for answer and embedding models, through the policy check. Real patient data on Cloudflare waits on the Volunteer Guide data-agreement decision.
- Options: (a) LangChain (recommended) (b) LlamaIndex
- Decided by: captain (via firstmate) - "yes but for volunteer guide they could afford model calls so we where looking cloudfare vercel as it was giving free for a certain limit will that be possible in this case" | phase 5, node T3-1
- Why: One toolset across parts; Volunteer Guide needs zero AI spend (firstmate reading: 'could not afford').
- Affects: section 3; section 1.4 gets one Cloudflare provider entry; Volunteer Guide prototype
- Status: active

## BD-016 - 2026-12-12 - Voice: two call modes, GPT Live default for now
- Decision: Voice has two call modes chosen by setting under one contract: live mode (OpenAI Realtime speech-to-speech inside Pipecat, default for now) and step mode (Sarvam speech-to-text, LangChain reply model, Sarvam text-to-speech). Live mode is the first direct-connector exception under rule C-3. Live mode processes outside India; the policy must allow it per data class before a call starts. Cost per minute is paid by the product; Kannada and English quality to be compared before going live.
- Options: (a) Sarvam step pipeline only (first draft) (b) two modes, GPT Live default
- Decided by: captain (via firstmate) - "It could be either one of them but I would like to, for now, use GPT Live for this." | phase 5, section 4, node C-6
- Why: Captain prefers GPT Live; The Kannada call product could afford a model call; keep Sarvam as a switchable mode.
- Affects: section 4, direct-connectors.md, UAT-7.1, UAT-9.1, UAT-22.1
- Status: active

## BD-017 - 2026-12-12 - Wait for a person is an open item in the product's review list
- Decision: A long job ends when the draft and its review mark are saved; the wait is an open item in the product's review list; the person's decision starts a second short LangGraph job for the final step (saved once). LangGraph interrupt stays available for short waits inside a job.
- Options: (1) open item in the review list, two short LangGraph jobs (recommended) (2) one LangGraph job paused until the person answers
- Decided by: captain (via firstmate) - "option 1" | phase 5, section 5, node T5-1
- Why: A check can take days and must survive updates; matches Design C.
- Affects: section 5; UAT-12.1
- Status: active

## BD-018 - 2026-12-12 - Vision release scope request from the builder check
- Decision: Defer the handwritten register prototype and support the Datalab reader in the Shop Invoice prototype with recorded responses. Use the Gate 0 scope update to confirm the printed invoice photo checks in English and Tamil.
- Options: (n/a)
- Decided by: captain (via firstmate) - "Option one sounds good but DataLab is the primary thing that we use for shop invoice so that is also something that we need to be able to do for this. Then I think that new one is Gemini that tried for Google Watch. For a lot of this handwritten photos, we can ignore for now. Moment, so we can ignore this for now." | T7-1, firstmate inbox 031; interpretation from firstmate
- Why: Datalab is the reader Shop Invoice uses today. Handwriting can wait.
- Affects: BR-6; AC-5.2, AC-6.1, AC-15.1; UAT-5.2, UAT-6.1, UAT-12.2, UAT-25.2; design sections 2 and 6
- Status: requested; Gate 0 scope update pending

## BD-019 - 2026-12-12 - Gate 0 approves the revised Vision release checks
- Decision: Use the printed Shop Invoice photos for English and Tamil Vision and replay the Datalab response for the invoice check. Defer handwritten photos. Approved brief SHA-256 00b05a69af438bea8f11c3c068aa77b9da45411b5314b66a96b494e98dbe1a9e.
- Options: (n/a)
- Decided by: captain (via firstmate) - "approve" | Gate 0 scope update, firstmate inbox 033; T7-1 confirmed in inbox 032
- Why: Tests the Shop Invoice reader while preserving localized photo proof, the language check, and the 0-rupee cap.
- Affects: BR-6; AC-5.2, AC-6.1, AC-15.1; UAT-5.2, UAT-6.1, UAT-12.2, UAT-25.2; design sections 2 and 6
- Status: supersedes BD-018 and updates the scope of BD-013

## BD-020 - 2026-12-12 - Gate A approves the framework design
- Decision: Approve the design traced to the revised Gate 0 brief. Planning is a later dispatch. Design index SHA-256 cfd71a9d31699698ae877ce1cbba78a427bebf194981d71a9112f2d8829624d0.
- Options: (n/a)
- Decided by: captain (via firstmate) - "yes to both" | Gate A (S1), firstmate inbox 034
- Why: The design covers the six parts and their acceptance checks, incorporates the builder-check changes, and keeps the release proof at 0 rupees.
- Affects: Design sections 1–6 plus addendum; planning may proceed under a later dispatch.
- Status: active

## BD-021 - 2026-12-12 - Gate B approves the framework build plan
- Decision: Approve the ten-unit local build plan and its zero-rupee proof. Plan SHA-256 7960b7add3b2e37336b1cfbd2d57d8fd231f84935466e5607238460cc99fad91. Implementation, installs and live product changes await separate authorization.
- Options: (n/a)
- Decided by: captain (via firstmate) - "approved" | Gate B (S2), firstmate inbox 036
- Why: The plan orders dependencies and maps all 25 agreed scenarios to local checks with made-up data.
- Affects: Units U01–U10, pre-check-in setup and acceptance proof
- Status: active

## BD-022 - 2026-12-13 - Accept the measured Sarvam step-mode limitation
- Decision: Continue the plan with the recorded experimental 549.826 ms step-mode result accepted as a known limitation. Keep GPT Live as the default. The candidate patch stays in evidence. Retain the unpatched branch timing gap for acceptance review.
- Options: (n/a)
- Decided by: captain (via firstmate) - "Captain chose option a: accept the 550 ms Sarvam step-mode result as a known limit of step mode and continue the plan. GPT Live stays the default live mode and passes the 300 ms target. Record the limit and the evidence at checkpoint 88fd104, and do not apply the candidate patch." | S14, Firstmate inbox 041; retry checkpoint 88fd104
- Why: The default Realtime path passed the 300 ms target in the synthetic fixture. The captain accepted the step-mode gap for continued work.
- Affects: U06 and UAT-7.1 evidence. The focused retry, branch behavior and acceptance record retain separate measured results.
- Status: active

## BD-023 - 2026-12-13 - Raise the minimum Python version to 3.11.5
- Decision: Require Python 3.11.5 or newer for both packages. Require a patched Soup Sieve when the document reader is installed and refresh the lockfile. Apply the approved S10 delta to the Gate A design and Gate B build plan.
- Options: (n/a)
- Decided by: captain (via firstmate) - "Captain approves Python 3.11.5 as the minimum version for the framework. Continue on Codex." | S10, Firstmate inbox 042
- Why: The scratch proof removed the affected dependency and the offline scan passed.
- Affects: Package metadata, documents extra and U02 local verification. The acceptance scenarios and Voice decision still apply.
- Status: active

## BD-024 - 2026-12-13 - The kit finalizes auto-approved drafts
- Decision: When a draft is marked approved automatically, the kit records an approve decision by system and its outbox row in the same transaction as the draft save, so finalize_job saves it exactly once through the existing save-once path.
- Options: A: kit records an automatic approve decision; B: each product finalizes auto-approved drafts itself
- Decided by: captain (via firstmate) - "Captain chose option A: the kit saves approved-automatically drafts. It records an automatic approve decision by system with an outbox row in the same transaction as the draft save, so finalize_job saves it exactly once through the same save-once path. Record the answer in issues.md I-1 and the design record, add a test, and continue the plan. | Firstmate inbox 045" | issue I-1, state/docs/evidence/issues.md
- Why: Every product gets clean statements in its records with the same save-exactly-once guarantee, and no product can forget the step.
- Affects: C5 kit store and document_job; UAT-11.1 and UAT-12.1 evidence; new unit C5a
- Status: active

## BD-025 - 2026-12-13 - The send gate accepts the country value global
- Decision: Policy accepts global as its own country value. A rule must list global by name for a route that declares it; global never matches through a two-letter rule. The Cloudflare route tests use global as design 3.4 says.
- Options: A: accept global as its own value; B: drop global from the design
- Decided by: captain (via firstmate) - "Captain chose option A, accept global: the send gate accepts global as its own country value; a rule must list global by name for a route that declares it, and global never matches through a two-letter rule. Switch the Cloudflare route tests to global as design 3.4 says, record the answer in issues.md I-2, and continue the plan. | Firstmate inbox 046" | issue I-2, state/docs/evidence/issues.md
- Why: Matches approved design 3.4 and keeps worldwide services blocked unless a rule names global on purpose.
- Affects: aifw/policy admit; C6 Cloudflare tests; new unit C6a
- Status: active

## BD-026 - 2026-12-13 - Each document type has its own dispatcher
- Decision: pending_decisions takes a document type name and lists only that type's pending decisions; dispatch_pending takes the finalizer's document type. One type can never block another type's dispatcher.
- Options: A: per-type dispatcher; B: one finalize job with all finalizers keyed by type; C: one store per type
- Decided by: captain (via firstmate) - "Captain answered 'option q', read by Firstmate as option A (q is next to a; there is no option Q): each document type has its own dispatcher. pending_decisions takes a document type name and lists only that type's pending decisions, and dispatch_pending takes the finalizer's document type. Record the answer in issues.md I-3, finish C5a on this basis with a test where statements and call notes share one store, and continue the plan. | Firstmate inbox 047 (captain's literal answer 'option q', read by Firstmate as option A)" | issue I-3, state/docs/evidence/issues.md
- Why: Smallest change; each product's save code stays separate; one kind of document can never block another.
- Affects: kit ReviewStore.pending_decisions, dispatch_pending; unit C5a
- Status: active

## BD-027 - 2026-12-13 - Record the Voice logging bug and continue
- Decision: Track T2-13 as a known bug and continue C9 work
- Options: (n/a)
- Decided by: captain (via firstmate) - "worst case log this a known bug and move to the next lets not stop for this" | S14, Firstmate inbox 051
- Why: The owner chose to keep implementation moving with the issue documented
- Affects: Voice privacy evidence, C8 security review, C9 and U10 sequencing
- Status: active

## BD-028 - 2026-12-13 - Use Astra for the independent review session
- Decision: Use fresh Codex gpt-6.3-astra for the scoped C8 and C9 assessment at 586afef
- Options: (n/a)
- Decided by: captain (via firstmate) - "yes go ahead" | Firstmate inbox 052
- Why: The owner authorized Astra in place of the queued reviewer
- Affects: Review model only. Same-model F1 still needs a qualified verdict, and the independent U10 author stays separate.
- Status: active

## BD-029 - 2026-12-13 - Run the Astra correction round
- Decision: Fix B1-B8 and I1-I8 in the triage order: records and outbound inputs, cap at dispatch and settlement, evidence and published knowledge, built-in bindings and Voice edge cases. Keep BD-022 and BD-027 in force.
- Options: (n/a)
- Decided by: captain (via firstmate) - "yes and i think it is switched to opus. | Firstmate inbox 053" | S14 aifw-astra-fix-round, triage-astra-052.md
- Why: The fixes protect the agreed privacy, evidence and spending rules
- Affects: C8 security gate, F1-F3, U03, U05-U08, C2, C3, C5; reviews must be independent of the Claude writer
- Status: active

## BD-030 - 2026-12-13 - Accept: Vision selects from reader quotes, never sends the image to a model
- Decision: Keep the code: inspect cleans the image, a reader (Docling local or Datalab) returns ImageRegion text and boxes, and the model selects from the quotes only. The image is never sent to a model. Accepted design change to 02 §2.1; no code change.
- Options: (n/a)
- Decided by: captain (via firstmate) - ""Yea" | Firstmate inbox 059 (architecture scout report, section Code compared with the approved design)" | aifw/vision/__init__.py:57-80; design 02 §2.1
- Why: Captain accepted the built behavior as the design
- Affects: Design 02 §2.1 vision path; no code
- Status: active

## BD-031 - 2026-12-13 - Accept: ImageRegion.quote is required
- Decision: Keep the code: ImageRegion.quote is required, not optional. Accepted design change to 01 §1.2; no code change.
- Options: (n/a)
- Decided by: captain (via firstmate) - ""Yea" | Firstmate inbox 059 (architecture scout report, section Code compared with the approved design)" | aifw/core/contracts.py:58-63; design 01 §1.2
- Why: Captain accepted the built behavior as the design
- Affects: Design 01 §1.2 contract; no code
- Status: active

## BD-032 - 2026-12-13 - Accept: no live-mode goal noting during the call in this release
- Decision: Keep the code: live mode does not note goals during the call. Notes come only from call_notes after the call. In-call goal noting is deferred beyond this release. Accepted design change to 04 §4.4; no code change.
- Options: (n/a)
- Decided by: captain (via firstmate) - ""Yea" | Firstmate inbox 059 (architecture scout report, section Code compared with the approved design)" | aifw/voice/__init__.py:132-147; design 04 §4.4
- Why: Captain accepted the built behavior and deferred the feature
- Affects: Design 04 §4.4; release scope; no code
- Status: active

## BD-033 - 2026-12-13 - Accept: usage rows use outcome and charge_basis, no reason_code
- Decision: Keep the code: aifw_usage_calls records outcome and charge_basis and has no reason_code column. Accepted design change to 01 §1.7; no code change.
- Options: (n/a)
- Decided by: captain (via firstmate) - ""Yea" | Firstmate inbox 059 (architecture scout report, section Code compared with the approved design)" | aifw/usage_postgres.py:40-54; design 01 §1.7
- Why: Captain accepted the built behavior as the design
- Affects: Design 01 §1.7 usage rows; no code
- Status: active

## BD-034 - 2026-12-13 - Fix the Anthropic route with an httpx2 guarded transport
- Decision: Option A for issue I-4: give the Anthropic SDK httpx2 clients whose transport sends through the same guarded model transport (policy gate, size and ceiling checks, spending cap), add a no-send construction test, and include it in the Codex round-2 review. Done in A13 (3c8dc9d).
- Options: A httpx2 guarded transport (recommended); B remove Anthropic from the supported list for this release
- Decided by: captain (via firstmate) - ""Option a" | Firstmate inbox 060 (decision key aifw-anthropic-httpx2)" | aifw/core/httpx2_bridge.py; aifw/core/models.py _provider_chat; issues.md I-4
- Why: The pinned anthropic 2.20.0 accepts only httpx2 clients, so the route could not build its client
- Affects: Anthropic provider route; tests/test_anthropic_route.py; proof venv gains the pinned Anthropic SDK
- Status: active

## BD-035 - 2026-12-14 - Seal Anthropic SDK debug logs from framework calls
- Decision: Option A for issue I-6: add the sealed-records filter to anthropic._base_client and anthropic._response, with a DEBUG boundary test on the real Anthropic route; check how to turn the SDK OpenTelemetry content mode off for framework clients before building that part.
- Options: A sealed-records filter and DEBUG test (recommended); B document that hosts must not turn on DEBUG
- Decided by: captain (via firstmate) - ""1 A works" | Firstmate inbox 063 (key aifw-anthropic-sdk-logs)" | aifw/core/models.py _SealedRecords; issues.md I-6
- Why: The SDK writes request options with customer text at DEBUG level
- Affects: Anthropic route logging; tests
- Status: active

## BD-036 - 2026-12-14 - Keep the proof runner's connection guard until process exit
- Decision: Option A for issue I-8: do not restore the socket functions; flush and exit inside the guard; add a runner self-test that a send from an exit handler is blocked and counted.
- Options: A guard until exit plus self-test (recommended); B local endpoints required in tests
- Decided by: captain (via firstmate) - ""4 A" | Firstmate inbox 063 (key aifw-proof-exit-egress)" | scripts/prove.py; tests/zero_egress.py; issues.md I-8
- Why: A library thread sent a request at interpreter exit after the guard ended
- Affects: Proof runner; UAT-4.1 evidence
- Status: active

## BD-037 - 2026-12-14 - Store Datalab conversion handles in a product-owned record
- Decision: Option A for A19b (N6, I8, D8): a Conversions protocol keyed by the source binding digest, an optional conversions= keyword on DatalabReader, a reference Postgres implementation in the kit; the poll deadline is transient again.
- Options: A Conversions record (recommended); B kit read intent, no public change
- Decided by: captain (via firstmate) - ""5 A" | Firstmate inbox 063 (key aifw-datalab-conversion-handle)" | aifw/documents/readers.py; kit/aifw_langgraph/store.py; design 09 Third-round design delta
- Why: A resumed job submitted and billed an accepted conversion again
- Affects: DatalabReader public keyword; new Conversions protocol; kit store
- Status: active

## BD-038 - 2026-12-14 - A Policy row with no adopted tool and a stated reason meets UAT-20.1
- Decision: Option A: the approved Policy reuse row (none adopted; OPA and Cedar considered and rejected, with the reason) meets UAT-20.1; the independent U10 author adjusts the assertion to accept a row that names no tool only when it gives a reason.
- Options: A accept the row (recommended); B adopt an external policy tool
- Decided by: captain (via firstmate) - ""2A" | Firstmate inbox 064 (key aifw-uat-20-1-policy-reuse)" | tests/acceptance/test_design.py test_uat_20_1; design reuse table
- Why: Brief and approved design disagreed on whether every part must adopt a tool
- Affects: UAT-20.1 assertion, by the U10 author only
- Status: active

## BD-039 - 2026-12-14 - Host traces of product-facing tool calls are product records
- Decision: Option A for I-7: host traces of the framework's product-facing typed tools are the product's records; the independent U10 author narrows the UAT-14.1 trace check to runs the framework creates itself.
- Options: A narrow the check (recommended); B seal tool runs from host callbacks
- Decided by: captain (via firstmate) - ""3A" | Firstmate inbox 064 (key aifw-uat-14-1-tool-traces)" | tests/acceptance/test_release.py test_uat_14_1; issues.md I-7
- Why: The tool outputs are results handed to the product's agent
- Affects: UAT-14.1 trace check, by the U10 author only
- Status: active

## BD-040 - 2026-12-14 - Narrow the 2A Semgrep waiver to two inline suppressions
- Decision: Firstmate narrowed the captain's 2A waiver: the check-wide Semgrep waiver leaves precheckin.toml, and two inline `nosemgrep` comments for rule python.sqlalchemy.security.audit.avoid-sqlalchemy-text.avoid-sqlalchemy-text suppress only the `text(_CURRENT)` and `text(_RETIRE)` calls (each comment on the line before the call, so ruff format keeps it in place) in aifw/knowledge/__init__.py.
- Options: keep the check-wide waiver; suppress only the two findings (chosen)
- Decided by: Firstmate, within captain decision 2A (Firstmate inbox 069, key aifw-semgrep-waiver-scope) | precheckin.toml; aifw/knowledge/__init__.py
- Why: The SQL is joined only from module constants (_UNIT); every value is a bound parameter. The check-wide waiver also hid any new Semgrep finding until 2027-03-14; the inline form keeps the Semgrep check blocking for new findings.
- Affects: S17 pre-check-in Semgrep result
- Status: active

AIFW became Quest Framework in 0.2.0.
