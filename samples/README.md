# Sample runs

These two sample directories use **live Adzuna advertisements** from the user's saved API runs. The raw postings were reclassified and the reports were recalculated offline with project version **1.1.3**. The original collection timestamps and run directory names are preserved in `run_provenance.json`; the Adzuna API was **not** queried again during this rebuild.

- `clear_request`: Data Analyst — Bengaluru, India; source run `run_20261215_051331`.
- `ambiguous_request`: Engineer — Texas, clarified to Software Engineer — Texas, USA; source run `run_20261215_052910`.

## Latest sample counts

| Metric | Data Analyst — Bengaluru | Software Engineer — Texas |
|---|---:|---:|
| Raw unique advertisements | 60 | 85 |
| Core occupation matches | 5 | 22 |
| Adjacent occupations | 10 | 13 |
| Non-matches | 45 | 50 |
| Distinct core employer labels | 4 | 17 |
| Non-predicted salary observations | 1 | 11 |

These are retrieved sample counts, not a census of all vacancies.

## Files in each sample

- `brief.json` and `brief.md`: structured and readable market brief.
- `postings.json`: **core** occupation matches used in primary metrics.
- `adjacent_postings.json`: **adjacent** occupations reported separately.
- `rejected_postings.json`: **non-match** titles with deterministic reasons.
- `raw_postings.json`: all unique provider records before classification.
- `questions_and_answers.json`: clarification prompts and recorded answers.
- `run_provenance.json`: original collection time, source run and offline-rebuild provenance.
- `run_state.json`: audit counts and search-state details.

## Interpretation notes

The Bengaluru sample has one non-predicted salary observation of INR 700,000. The report lists this individual observation with its posting ID but suppresses the median, quartiles, minimum/maximum market distribution and salary recommendation. One observation is not a market salary distribution. The pay period is a configured assumption and must be verified against the original listing.

The Texas sample has 11 non-predicted salary observations among 22 core matches. Distribution statistics are shown because the count meets the configured five-observation minimum. However, the annual pay period remains a configured assumption because the basic Adzuna response does not supply reliable per-posting period metadata. Verify original advertisements before using these comparisons.

Two slash-separated mixed-occupation titles in the Texas sample are classified as adjacent rather than core: Software Engineer/Data Scientist and Data Warehouse Developer/Software Engineer. Their advertised pay is consequently excluded from the primary Software Engineer salary statistics.

The Texas interaction records two clarification questions: engineering discipline and geographic scope. The source transcript is retained, and the current classifier's updated results are recalculated from the raw records. A fresh CLI run on v1.1.3 is still recommended for a release-version end-to-end demonstration.

Skill frequencies are observed mentions in job titles and Adzuna-returned description text. Provider descriptions may be snippet-length or truncated, so missing a skill mention does not prove the complete job description omits that skill.

## Rebuild from saved API output

To regenerate these samples from the saved run folders without making new API requests:

```powershell
python scripts/rebuild_live_samples.py --outputs-dir outputs --samples-dir samples
```

The tool selects the newest matching saved Data Analyst/Bengaluru run and clarified Software Engineer/Texas run, preserves collection timestamps, and applies the current deterministic occupation and market-statistics logic.
