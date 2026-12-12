# Business brief - aifw shared AI framework

<!-- No approval line here: Gate 0 approval lives in the decision log and the checkpoint (bound to this file's hash), so nobody has to edit the brief after it is approved. -->

## Why

Each of our products (Banking, RetailSync, Sittilingi SHG, Vismaye Kalike, DoctorNet, Kinfold) needs the same AI jobs: read documents and photos, talk on phone calls, and answer questions from approved documents.
Today each product builds these jobs alone, or does not have them.
We want one shared framework that every product uses, so that each AI job is built once, shows where every answer came from, and follows the same data rules.
The goal is the framework itself.
The Banking pilot and the other products are only simple examples that prove the framework works.

## Words used in this brief

- **Framework**: the shared AI building blocks that our products use. Products install it inside their own service.
- **Part**: one building block of the framework. There are six: Documents, Vision, Voice, Knowledge, Policy and the shared kit.
- **Proof** or **source**: where an answer came from, for example the document, page and exact words.
- **Outside service**: an AI company or tool that runs outside our own computers, for example Gemini, Claude or a text-reading service. When data goes to an outside service, it leaves our system.
- **Policy check**: the check, before any data leaves our system, that the outside service is allowed for this kind of data and this country.
- **Long job**: a job that has several steps, tries again after a failure, waits for a person, or must carry on after a computer restart.
- **Quick call**: one single request with one answer, for example "read this one photo".
- **Shared kit**: an optional add-on to the framework that runs long jobs. It is built on LangGraph, an existing free tool for long jobs.
- **LangChain**: an existing free tool that gives one common way to call many AI models and to change from one model to a different one.
- **Pipecat**: an existing free tool for the live sound of a phone call.
- **Made-up data** (synthetic data): test data that we invent. It contains no real customer.
- **Document type**: one kind of document that a product reads, for example "Indian bank statement" or "shop invoice".
- **Agent**: an AI helper inside a product that decides which framework parts to use for a task.

## Requirements

### What the framework is

- BR-1 The first release includes all six parts: Documents, Vision, Voice, Knowledge, Policy and the shared kit. (must)
  Said: "include all 6 parts"
- BR-2 The goal is to get the framework right. Each product use case is a very simple prototype on made-up data, and not every product needs to be present. (must)
  Said: "The goal of this exercise, again, is to get the framework right and each of these use cases can be very simple prototypes. I'm not even looking for each of them to be present."
- BR-3 A part is done when its simple prototype works from start to end on our own computers with made-up data. Going live with real users is a later decision for each product. (must)
  Said: "local is working with synthetic data"
- BR-4 The framework costs 0 rupees in this release: no real customer data and no paid AI services. Free local tools or recorded answers stand in for outside services. (must)
  Said (firstmate spec for this run): "Spend cap is 0 rupees. No paid model or service calls, no real customer data"

### What each part does

- BR-5 Documents: the framework reads a document and returns each field with its proof: the document, the page and the exact words. (must)
  Said: approved slice, Gate 0 "yes" and Gate A "option 1" (2026-12-12).
- BR-6 Vision: the framework reads a photo or PDF of printed text, such as an invoice or bank statement, and returns each field with the place it was found. Vision reuses an existing reading tool. The RetailSync invoice example supports Datalab, the reading tool RetailSync uses today. (must)
  Said: "Vision must reuse an existing parser (Docling, Unstructured, LlamaParse or Datalab) behind Extractor" and "DataLab is the primary thing that we use for retail sync so that is also something that we need to be able to do for this" (captain via firstmate).
- BR-7 Voice: the framework runs a live phone call. It listens, knows when the caller stops, speaks the reply, and stops talking when the caller interrupts. (must)
  Said (captain re-posted table): "Runs a live phone call: listens, knows when the caller stops, speaks the reply, stops when the caller interrupts"
- BR-8 Knowledge: the framework answers a question only from approved documents and shows the document and passage. When no approved document has the answer, it says it does not know. (must)
  Said: "yes" (G-4).
- BR-9 Policy: the framework decides which outside service a product may use, for which kind of data, in which country, and how long the service may keep the data. The policy check happens before any data leaves our system; a service that is not allowed, or whose country is unknown, gets no data. (must)
  Said (captain re-posted table): "Decides which AI provider a product may use, in which region, how long data is kept"
- BR-10 The country is a setting of each installation, not code. India now; a US installation later is a settings change. (must)
  Said: "This needs to be flexible because we may move to the US market after that... Things can be moved to a different region if needed."
- BR-11 Review: each result is marked either "approved automatically" or "needs a person to check", with the reasons. Rules set for each document type decide this. A person does not have to check at once; the check can happen later. (must)
  Said: "In certain cases you don't need a human review and in certain ones you would need a human review. More likely it won't be a real-time human review... We will log it somewhere, saying that these things need review and these things don't need review."
- BR-12 Shared kit: an optional add-on that runs long jobs. It pauses for a person, carries on after a restart, tries again after a failure, and saves each approved result only once. A product that makes only quick calls does not have to install it. (must)
  Said: "lets have have an optional kit"; "yes" to Design C.

### Rules for every part

- BR-13 Every answer from every part shows where it came from. Documents and Vision: the document, page or area of the photo, and the exact words. Voice: the moment in the call. Knowledge: the approved document and passage. (must)
  Said: "yes" (G-4).
- BR-14 The framework does not keep customer content (photos, call recordings, text). It hands every result back to the product, and the product decides what to keep and for how long. The framework's own records hold only times, counts, costs and reason codes. (must)
  Said: "yes" (G-6).
- BR-15 Languages: English and Tamil for the framework, and Kannada for Voice. (must)
  Said: "if it's relevant to the framework, then English and Tamil is good enough. For Vismaye Kalike, the wise agent is doing Canada." Then "yes" to Kannada ("Canada" was dictation).
- BR-16 Agents live in the products, not in the framework. A product's agent can use each part as a tool. (must)
  Said: "I think the agent should exist within the product, which can call any of these visions and voice as tools"
- BR-17 Products run the framework inside their own service on our own servers. No outside platform has to run it. (must)
  Said: "monoservice - our own servers"
- BR-18 There is one framework, written once. A product written in another programming language uses it through one shared description, not through a second copy. (must)
  Said: two copies "doesn't sound like a good thing"; then "yes" to one implementation with a generated client.
- BR-19 A developer with an AI coding agent adds a new document type. There is no settings screen for non-developers in this release. (must)
  Said: "For now it won't be configurable. I think it'll be like AI coding agents do these things as in a developer"

### Do not reinvent the wheel

- BR-20 Reuse or build: for each part, the technical design (phase 5) must name the existing tool it reuses and give the reason for any new code. New code is only for the shared result format with proof, the proof rule, the policy rules and thin connectors to existing tools. (must)
  Said: "how much of the framework functionality is already present in Langgraph, Langchain, CrewAi kind of framework that we are re-inventing the wheel"
- BR-21 Which tool does which job: every call to a general AI model (such as Gemini, Claude or GPT) goes through LangChain, which also lets a product change model by a setting. Every long job in every part runs on LangGraph through the shared kit. A quick call goes through LangChain without LangGraph. Pipecat is used only for the live sound of a phone call. (must)
  Said: "yes So yes but are there cases where we want to override LangChain also and do pure vanilla calls?"
- BR-22 When a part may skip LangChain: special services that are not general AI models (text reading from images, PDF readers, speech, telephone) use a direct connector. A general AI model may skip LangChain only when LangChain lacks a needed feature or is too slow, and the reason is recorded. Every connector returns the same framework result and passes the same proof check and policy check. (must)
  Said: "yes yes"
- BR-23 LangGraph wherever needed: for every part, the technical design must say where LangGraph is used and where it is not, with the reason. LangGraph is used wherever a job has steps, retries, waits for a person, or must carry on after a restart. (must)
  Said: "for each of these visions and everything, it was told that the LangGraph would be leveraged wherever it is needed. I want to make sure that that is done for this case also."

### Nice to have

- BR-24 Cost: the framework records each call to an outside AI service with the product, the service and its cost (or "cost unknown"), so each product sees its cost per month. Each product can set a monthly limit; at the limit, paid calls stop with a clear "limit reached" answer. (should)
  Said: "nice to have capability"

### Effort target

- BR-25 The framework saves effort: a developer with an AI coding agent adds a new document type (its fields, its checks and one made-up sample) in one working day, with no change to the framework itself; and changing a part to a different AI provider needs only a setting change, with no code change. (must)
  Said: "yes" (G-8).

## Success criteria

Each criterion is checked on our own computers with made-up data.

- AC-1.1 All six parts exist in the first release, and each one has at least one passing scenario below.
- AC-2.1 Each simple prototype below runs with the framework alone; no product repository has to change.
- AC-3.1 Every simple prototype runs from start to end on our own computers with made-up data, with no step done by hand.
- AC-4.1 A full run of every scenario sends 0 requests to paid services and uses 0 real customer records.
- AC-5.1 For a made-up Indian bank statement, 100% of the returned fields show document, page and exact words, and each set of exact words is found on that page.
- AC-5.2 For a made-up shop invoice read through Datalab using recorded responses, 100% of the returned fields show document, page and exact words.
- AC-6.1 For photos of made-up printed invoices in English and Tamil, every returned value shows the area of the photo where it was found. The result marks an unreadable value "cannot read".
- AC-7.1 In a made-up Kannada phone call, the reply starts after the caller stops talking, and when the caller talks over the reply, the reply stops.
- AC-8.1 For a question that an approved document answers, the answer names that document and passage.
- AC-8.2 For a question that no approved document answers, the answer is "I do not know" (or the same in Tamil), with no invented answer.
- AC-9.1 When a part tries to send data to a service that the policy does not allow, or whose country is unknown, 0 bytes of data leave, and the product gets a clear "not allowed" result.
- AC-10.1 Changing an installation from India to US is done by changing settings only; 0 lines of code change.
- AC-11.1 Each result is marked "approved automatically" or "needs a person to check", with at least one reason for "needs a person to check"; changing the rule for a document type changes the mark with no code change.
- AC-12.1 A long job that waits for a person carries on after the computer restarts, and an approved result is saved exactly once, even when the approval is sent twice.
- AC-12.2 A product that uses only quick calls runs without the shared kit installed.
- AC-13.1 100% of answers from Documents, Vision, Voice and Knowledge in the scenarios show their source.
- AC-14.1 After all scenarios run, the framework's own records contain no photo, recording or customer text.
- AC-15.1 Vision and Knowledge scenarios pass in English and in Tamil; the Voice scenario passes in Kannada.
- AC-16.1 A simple product agent uses Vision and Knowledge as tools, and cannot reach a document outside the case it was given.
- AC-17.1 Every prototype runs inside one ordinary program on our own computer, with no account on an outside platform needed to run it.
- AC-18.1 A product written in another programming language gets a result from the framework through the shared description, with no second copy of the framework.
- AC-19.1 A new document type is added as developer files only; there is no settings screen.
- AC-20.1 The technical design has a table with one row for each of the six parts: the existing tool it reuses, and the reason for any new code. No part has an empty row.
- AC-21.1 Changing a part from one general AI model to another (for example from Gemini to Claude) is a setting change; 0 lines of product code change.
- AC-22.1 Every connector that skips LangChain has a written reason; every connector passes the same proof check and policy check.
- AC-23.1 The technical design says, for each of the six parts, where LangGraph is used and where it is not, with the reason.
- AC-24.1 (should) After the scenarios run with test prices, each product's cost for the month is shown, and a product at its limit gets "limit reached" with 0 further paid calls.
- AC-25.1 A developer with an AI coding agent adds a new document type (fields, checks, one made-up sample) in at most one working day, and 0 lines of the framework change.
- AC-25.2 Changing a part to a different AI provider changes settings only; 0 lines of code change (the same check as AC-21.1).
- Business outcome to watch after launch (not part of UAT): how many products use the framework, and how long a new use case takes to add.

## Acceptance scenarios (UAT plan)

All scenarios use made-up data on our own computers.
A business person can run each one and check the result by eye.

### Framework scope

- UAT-1.1 (AC-1.1) Given the first release, when a person lists the parts and their scenarios, then all six parts are present and each has a passing scenario.
- UAT-2.1 (AC-2.1, AC-3.1, AC-17.1) Given a clean copy of the framework on our own computer with no outside platform account, when a person runs every simple prototype, then each runs from start to end with no step done by hand and no change to any product repository.
- UAT-4.1 (AC-4.1) Given all scenarios, when they run with outside connections watched, then 0 requests go to paid services and no real customer record is used.

### Banking: bank statement (Documents, Vision, Policy, Review, Shared kit)

- UAT-5.1 (AC-5.1, AC-13.1) Given a made-up Indian bank statement, when Banking asks the framework to read it, then every returned field shows document, page and exact words, and the person finds those exact words on that page.
- UAT-9.1 (AC-9.1) Given an installation whose rules allow only services in India, when Banking tries a service that is outside India or of unknown country, then no data leaves and Banking sees "not allowed".
- UAT-10.1 (AC-10.1) Given the India installation, when a person changes the settings to US, then the US rules apply and no code changed.
- UAT-11.1 (AC-11.1) Given the statement rule "a person checks every statement", when Banking reads the statement, then the result is marked "needs a person to check" with the reason; when the rule changes to "check only problems" and the statement has no problems, the same statement is marked "approved automatically".
- UAT-12.1 (AC-12.1) Given a statement waiting for a person, when the computer restarts and the person then approves twice, then the job carries on and the approved statement is saved exactly once.

### RetailSync: shop invoice (Documents, Vision)

- UAT-5.2 (AC-5.2, AC-13.1) Given a made-up shop invoice and a recorded Datalab response, when RetailSync asks the framework to read it through Datalab, then every returned field shows document, page and exact words.
- UAT-21.1 (AC-21.1) Given the invoice prototype uses one general AI model, when a person changes the setting to a different model (stood in by a recorded answer), then the prototype still returns fields with proof and no product code changed.
- UAT-6.1 (AC-6.1, AC-15.1) Given photos of made-up printed invoices in English and Tamil, one with an obscured value, when RetailSync asks the framework to read them, then each readable value shows its photo area and the obscured value is marked "cannot read".
- UAT-12.2 (AC-12.2) Given the photo invoice prototype uses only a quick call, when the shared kit is absent, then the prototype still works.

### Vismaye Kalike: Kannada phone call (Voice)

- UAT-7.1 (AC-7.1, AC-15.1) Given a made-up Kannada call, when the caller stops talking, then the reply starts; when the caller talks over the reply, then the reply stops.
- UAT-13.1 (AC-13.1) Given the same call, when the call ends, then each noted answer shows the moment in the call it came from.

### DoctorNet: answers from the volunteer guide (Knowledge, Agent)

- UAT-8.1 (AC-8.1, AC-15.1) Given a made-up volunteer guide, when a volunteer asks a question that the guide answers (once in English, once in Tamil), then the answer names the guide and the passage.
- UAT-8.2 (AC-8.2) Given the same guide, when a volunteer asks a question the guide does not answer, then the answer is "I do not know", with no invented answer.
- UAT-16.1 (AC-16.1) Given a simple DoctorNet agent working on one case, when it uses Knowledge and Vision as tools and then asks for a document from another case, then it gets the answers for its own case and is refused the other case's document.

### Rules for every part

- UAT-14.1 (AC-14.1) Given all scenarios have run, when a person opens the framework's own records, then they see only times, counts, costs and reason codes, and no photo, recording or customer text.
- UAT-18.1 (AC-18.1) Given a small prototype written in another programming language, when it asks the framework to read the made-up invoice, then it gets the same result with proof, using the shared description.
- UAT-22.1 (AC-22.1) Given the list of connectors, when a person checks each connector that skips LangChain, then each has a written reason, and each passes the same proof check and policy check as the others.

### Reuse and LangGraph (checked on the technical design, before building)

- UAT-20.1 (AC-20.1) Given the technical design, when the captain reads the reuse table, then each of the six parts names the existing tool it reuses and the reason for any new code.
- UAT-23.1 (AC-23.1) Given the technical design, when the captain reads the LangGraph table, then each of the six parts says where LangGraph is used and where it is not, with the reason.

### Nice to have

- UAT-24.1 (AC-24.1, should) Given test prices and a monthly limit for Banking, when the scenarios run, then Banking's cost for the month is shown, and after the limit is reached the next paid call gets "limit reached".

### Effort target

- UAT-25.1 (AC-25.1, AC-19.1) Given the finished framework, when a developer with an AI coding agent adds a new made-up document type (for example a purchase order) with its fields, checks and one sample, then it works within one working day and the framework's own files are unchanged.
- UAT-25.2 (AC-25.2) Given the RetailSync photo invoice prototype, when a person changes the photo-reading provider setting (stood in by a recorded answer), then the prototype still returns values with their photo areas and no code changed.

## Out of scope

- Real customer data, real bank statements, real phone calls with real people, and paid AI services.
- Going live in any product; each product decides that later.
- Changes inside the product repositories (RetailSync, Sittilingi SHG, Vismaye Kalike, DoctorNet, Kinfold).
- Kinfold prototype and the Sittilingi handwritten register photo (later releases).
- Languages other than English, Tamil and Kannada.
- A settings screen for non-developers.
- Agents inside the framework.
- Tool choices other than RetailSync invoice support for Datalab (decided in the technical design under BR-20 to BR-23).

## Open business decisions

- (none)

## Assumptions (agent, my call - listed for Gate 0)

- A-1 Vision reads photos and PDFs. Documents provides the shared result with proof for each field. The Banking statement and RetailSync invoice prototypes use both parts.
- A-2 Each simple prototype runs with the framework itself; no product repository changes in this release. The existing Banking pilot stays as the first caller.
- A-3 Prototype mapping: Documents - Banking statement and RetailSync invoice; Vision - printed RetailSync invoice photo; Voice - Vismaye Kalike Kannada call; Knowledge - DoctorNet volunteer guide; Policy and shared kit - Banking. (Approved "yes" at G-2, then made "very simple prototypes" by the captain's later words.)
- A-4 The English and Tamil test uses printed RetailSync invoice photos for Vision and DoctorNet guide questions for Knowledge.
- A-5 Accuracy targets for real documents (how many fields must be right with no person's change) are set by each product before it goes live; this release measures proof and rules, not accuracy on real data.
- A-6 When an outside service fails or is too slow, the product gets a clear failure result and nothing half-saved.
