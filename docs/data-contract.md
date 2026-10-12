# Data contract

Owner: Nhi (Peer A) · Reviewer: Tin

Source: UCI Bank Marketing, `code/data/raw/bank-additional-full.csv` — 41,188 rows, 20 inputs + target `y`,
semicolon-separated, header row, rows **in date order** (May 2008 – Nov 2010).
Descriptions are from `code/data/raw/bank-additional-names.txt`; ranges were measured on the full file.

## Raw schema

| # | Name | Type | Allowed values / range | Description |
|---|---|---|---|---|
| 1 | `age` | numeric | 17 – 98 | Age of the client |
| 2 | `job` | nominal | admin., blue-collar, entrepreneur, housemaid, management, retired, self-employed, services, student, technician, unemployed, unknown | Type of job |
| 3 | `marital` | nominal | divorced, married, single, unknown | Marital status ("divorced" means divorced or widowed) |
| 4 | `education` | nominal | basic.4y, basic.6y, basic.9y, high.school, illiterate, professional.course, university.degree, unknown | Education level |
| 5 | `default` | nominal | no, yes, unknown | Has credit in default? |
| 6 | `housing` | nominal | no, yes, unknown | Has a housing loan? |
| 7 | `loan` | nominal | no, yes, unknown | Has a personal loan? |
| 8 | `contact` | nominal | cellular, telephone | Contact communication type (last contact) |
| 9 | `month` | nominal | mar, apr, may, jun, jul, aug, sep, oct, nov, dec (no jan/feb in the data) | Last contact month of year |
| 10 | `day_of_week` | nominal | mon, tue, wed, thu, fri | Last contact day of the week |
| 11 | `duration` | numeric | 0 – 4918 (seconds) | Last contact duration. **Known only after the call → leakage; benchmark use only** |
| 12 | `campaign` | numeric | 1 – 56 | Number of contacts during this campaign for this client (includes the last contact) |
| 13 | `pdays` | numeric | 0 – 27, or **999** | Days since the client was last contacted in a previous campaign; 999 = "not previously contacted" (a code, not a number) |
| 14 | `previous` | numeric | 0 – 7 | Number of contacts before this campaign for this client |
| 15 | `poutcome` | nominal | failure, nonexistent, success | Outcome of the previous marketing campaign |
| 16 | `emp.var.rate` | numeric | −3.4 – 1.4 | Employment variation rate, quarterly indicator |
| 17 | `cons.price.idx` | numeric | 92.201 – 94.767 | Consumer price index, monthly indicator |
| 18 | `cons.conf.idx` | numeric | −50.8 – −26.9 | Consumer confidence index, monthly indicator |
| 19 | `euribor3m` | numeric | 0.634 – 5.045 | Euribor 3-month rate, daily indicator |
| 20 | `nr.employed` | numeric | 4963.6 – 5228.1 | Number of employees, quarterly indicator (thousands) |
| 21 | `y` | nominal (class) | no, yes | Has the client subscribed to a term deposit? (~11.3% yes) |

Missing values: none as empty cells; categorical gaps are coded as the value `unknown` (see decisions.md #2).

## Cleaned schema (Preprocessor output)

> **TO AGREE AT KICK-OFF.** Nhu's (Peer B) evaluation code depends on this table: attribute names,
> types and the class attribute `y` must not change after it is agreed without telling the team.
> Until then, `preprocess` outputs the raw schema unchanged.

| # | Name | Type | Allowed values / range | Derived from / rule (decisions.md #) |
|---|---|---|---|---|
| | | | | |
