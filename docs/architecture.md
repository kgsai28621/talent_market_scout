# Talent Market Scout — Architecture and Implementation Notes

## Architecture

The application is an explicit LangGraph `StateGraph` with a `ScoutState` TypedDict. The state stores the hiring request (`role`, `location`, `seniority`, `work_mode`, `request_details`, `country_code`), intake decision and clarification data, proposed search plan, retry/tool-call counters, normalized postings, search history/warnings, model messages, batch analyses, deterministic metrics, and the final brief/Markdown. The design separates orchestration state from the Pydantic schemas used for validated model outputs.

The graph begins with `assess_intake`. A clear request goes directly to `plan_search`; an ambiguous request enters `clarify_request`, where `interrupt()` surfaces up to three targeted questions. The CLI and Streamlit UI resume the same `thread_id` using `Command(resume=answers)`. `InMemorySaver` supplies checkpointing for the assessment and local demonstration. An optional second interrupt (`ENABLE_PLAN_APPROVAL=true`) lets the user approve or edit the search plan before fetching.

The `plan_search` node creates title variants, geography, country code, date window and target result count. `fetch_agent` binds the `search_jobs` LangChain `@tool` to `ChatOllama`; the model chooses search terms and tool arguments. LangGraph's `ToolNode` executes the API request. The tool sends only a compact summary back to the model and keeps full normalized postings in its tool artifact, avoiding large job descriptions in the Qwen context. The graph collects artifacts and deduplicates by provider ID (or a stable fingerprint), then classifies job titles deterministically as **core**, **adjacent** or **non-match**. Description-only role mentions do not qualify. Core matches drive sufficiency checks and primary market metrics; adjacent roles are disclosed separately; non-matches retain their rejection reason. The search can broaden at most twice without changing the requested occupation or geography. A deterministic tool/API fallback protects the run when the local model fails to emit a tool call.

`prepare_analysis` splits the retrieved postings into manageable batches. LangGraph's `Send` API fans each batch to `analyze_batch`, which uses Pydantic `BatchAnalysis` output to describe demand, pay and skills. `merge_analysis` computes posting counts, employer frequencies, salary percentiles, skill counts, evidence IDs and the final summary in Python. Predicted pay is excluded from disclosed-salary statistics, period mismatches are not mixed, and all salary distribution statistics and a salary band are withheld below five comparable records; individual observations are listed with posting IDs instead. Per-skill confidence uses the count supporting that skill. The hiring outlook uses a provisional `Competitive` label with an explicit limitation because job ads do not reveal candidate supply or time-to-hire. The final `MarketBrief` is a Pydantic model and is serialized to JSON and Markdown.

## Human-in-the-loop

The clarification interrupt is placed after intake assessment and before search planning, so an ambiguous role does not trigger a misleading API request. The interrupt payload includes the question list and expected answer fields. The UI renders those fields; the CLI asks one question at a time. Both preserve the graph's original thread ID and resume with `Command(resume=...)`. If the user gives incomplete answers, the agent retains unresolved original values and records assumptions rather than silently guessing. The optional plan-review interrupt is placed after search planning but before any jobs API call.

## Failure modes and safeguards

- **Ambiguous request:** deterministic checks supplement the LLM's intake classification; unanswered fields are recorded as assumptions.
- **Tool-call failure:** API exceptions, rate limits and timeouts become warnings; temporary 429/5xx and timeout failures get bounded exponential-backoff retries, the model can try another approved title variant, and a deterministic fallback query is available. HTML provider errors are sanitized.
- **Sparse market:** the search can broaden terms at most twice, then continues with the available sample and explicitly warns about limited evidence.
- **Duplicate ads:** provider IDs are used as the primary deduplication key; title/company/location/date form a fallback fingerprint.
- **Occupation relevance:** title-based profiles classify ads as core, adjacent or non-match before sufficiency checks and analysis. Core postings drive the primary metrics; adjacent postings are disclosed separately; non-matches retain the rule/reason for audit.
- **LLM contradicts structured fields:** explicit clarification answers override model output. Deterministic Python calculations—not model-generated warnings—control reported salary, skill and demand values.
- **Large result set:** batches are capped at a configurable size and fanned out with `Send` to respect the local model context window.
- **Malformed structured output:** JSON Schema mode is attempted first, followed by function-calling mode. If both fail, deterministic fallback summaries and metrics are still produced.
- **Missing pay:** predicted, invalid and period-mismatched amounts are excluded from advertised-pay percentiles; predicted and missing records have separate counts, and disclosure share is reported over core-match postings only.
- **Salary-period ambiguity:** Adzuna's basic job-search response does not explicitly identify a pay period in its example schema. The implementation exposes the default period as configuration and includes it in the report; it must be validated for the selected country before compensation decisions.
- **Hiring outlook:** the implementation emits a provisional `Competitive` label rather than infer talent scarcity from salary nondisclosure or salary dispersion. Job ads do not measure candidate supply, application volume, time-to-hire or offer acceptance.

## What I would build next

I would replace the in-memory checkpointer with a durable database-backed saver, add a LangGraph Store for approved user preferences, cache provider responses with freshness metadata, add a second independent data source to triangulate demand, and implement salary-period validation using provider-specific metadata. I would also add monitoring for API errors and structured-output failures, plus a reviewed skill ontology and automated evidence-lineage checks before allowing a client-facing export.


### v1.1.1 evidence-quality refinements

Clarification questions are deduplicated by semantic field (role specialization, geography, seniority, and work mode), with deterministic intake questions taking precedence over differently worded LLM suggestions. Each answer is mapped to its field before resumption. Employer counts are computed from all distinct employer labels in the complete core-match sample; the report's employer table remains a top-ten display. Compensation analytics apply Tukey's 1.5×IQR rule when at least five comparable records exist. Outliers are flagged with posting IDs but retained in descriptive statistics pending human source verification. The report also identifies the configured salary-period assumption and notes that job-ad descriptions returned by the provider may be truncated, limiting skill-mention coverage.


## Occupation relevance classification (v1.1.3)

Every unique advertisement is classified from its job title into one of three buckets:

- **Core:** direct occupation titles. These postings drive primary demand, compensation, skill and employer statistics.
- **Adjacent:** related job families (for example BI/reporting roles in a Data Analyst search, or specialized frontend/backend developer titles in a Software Engineer search). They are disclosed in a separate section and are not mixed into the primary benchmark.
- **Non-match:** titles outside the requested occupation family. They are retained in the rejection audit with the rule/reason.

This conservative split prevents accounting, transaction-reporting or other adjacent analyst jobs from being silently treated as direct Data Analyst vacancies. The rules are deterministic and explainable, but still require periodic review as job-title conventions change.

The skill taxonomy is also expanded across spreadsheet/BI tools, statistics, data preparation, data platforms, enterprise applications and software engineering. Skill counts are observed mentions in provider-returned titles/descriptions; Adzuna descriptions may be snippets, so absence of a detected skill is not proof it is not required.


## v1.1.3 sparse-salary and mixed-role safeguards

The salary analytics require at least five comparable, non-predicted observations before publishing a distribution (minimum, quartiles, median or maximum) or a salary band. With one to four records, the report retains individual advertised values and source posting IDs but withholds market distribution statistics. Two slash-separated mixed-occupation Software Engineer titles in the saved Texas run (Software Engineer/Data Scientist and Data Warehouse Developer/Software Engineer) are classified as adjacent signals, not core Software Engineer postings. The JSON demand field `unique_core_postings_analysed` is explicitly named to distinguish it from the raw provider count.
