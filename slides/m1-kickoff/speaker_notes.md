# Call Smarter · M1 kick-off · Speaker notes

**Presenter:** Tín · **Audience:** Nhi and Nhu (CS students, new to data mining)
**Deck:** `m1_kickoff.pdf`, 37 numbered slides plus section dividers. The slide numbers below match the `n/37` in the bottom-right corner of each slide.

---

## How to use these notes

Each slide has up to six parts:

| Part | What it is |
|---|---|
| **Goal** | The one idea the slide must get across. If you forget everything else, say this. |
| **Say** | A script in plain words. Read it, or say it in your own words (Vietnamese is fine). |
| **Point at** | What to show on the slide while you talk. |
| **Ask them** | A quick check that they followed, with the answer you want. Don't skip these. If they can't answer, explain again before moving on, because the next slide builds on it. |
| **If they ask** | Questions they are likely to ask, with answers. |
| **Careful** | Places where the slide simplifies something. Know the full story in case someone pushes. |
| **Bridge** | The sentence that leads into the next slide. |

### Timing (about 80 minutes)

| Part | Slides | Minutes |
|---|---|---|
| Opening | title, 1–2 | 4 |
| Crash course | 3–10 | 22 |
| The data and the map | 11–12 | 4 |
| §1 Scoring | 13–15 | 9 |
| §2–§4 Leakage, strange values | 16–20 | 10 |
| §5–§6 Duplicates, outliers | 21–23 | 6 |
| §7 Repeated and useful columns | 24–28 | 9 |
| §8–§9 Drift, split, Weka check | 29–32 | 7 |
| §10 Handoff, decisions, M2 | 33–35 | 10 |

**If you only have 45 minutes:** skip slides 26 (χ²) and 27 (information gain); they are good for the report and the midterm but no decision depends on them. Give slides 6, 22 and 24 about 30 seconds each. Keep the crash course otherwise intact: everything later depends on it.

### Before the meeting

- Rebuild the PDF on the day. The title slide shows the date you compiled it.
- Have open: these notes (phone or second screen), `docs/decisions.md` in an editor so you can mark rows DECIDED live, and `docs/data-contract.md`.
- Optional: Weka Explorer with `data/bank-additional-full-raw.arff` loaded. In the Preprocess tab, clicking `y` or `duration` shows the class colours live if someone wants to see the raw data.
- Rehearse slides 9, 10, 13 and 15 out loud once. They carry the rest of the talk.
- Open the meeting with a ground rule: *"Interrupt me any time. If a slide doesn't make sense, that's my explanation's fault, not yours."*

### The numbers to know by heart

| What | Number |
|---|---|
| Calls in the file | 41,188 |
| Subscribers (yes) | 4,640 = **11.27%** (about 1 in 9) |
| ZeroR ("always no") accuracy | 88.73%, finds 0 subscribers |
| Recall denominator, always | 4,640 |
| `duration` effect (feasibility run) | ROC-AUC 0.78 → 0.94 |
| Rows with any "unknown" | 10,700 = 26%; they say yes 7.3% vs 12.7% for the rest |
| `default` unknown vs no | 5.2% vs 12.9% yes |
| `pdays = 999` but contacted before | 4,110 rows |
| J48 over 5 seeds | raw 0.698–0.711 vs 999 → missing 0.729–0.732 |
| Duplicates | 12 true copies; 1,784 if you drop `duration` first |
| Age 60+ | 39.6% yes |
| `euribor3m` vs `emp.var.rate` | r = 0.97 |
| Distinct combinations of the 5 economic columns | 375 |
| Drift | 2.1% yes (oldest slice) → 52.1% (newest) |
| Date split vs stratified | train 6.4% / test 30.8% vs 11.3% / 11.3% |
| Weka ROC-AUC, cleaned data | Logistic 0.791, Naive Bayes 0.774, J48 0.731, ZeroR 0.500 |

---

## Opening

### Title slide (no number)

**Goal:** set the purpose of the meeting.

**Say**
> This meeting has two goals. First: by the end, you should understand *why* each Step 1 decision was made, well enough to defend it at the final presentation, because the lecturer can ask any of us. Second: we decide together. Everything I show today is a proposal until the three of us agree, and once we agree, Nhi codes it next week.
>
> None of us had data mining before this course, and I had to learn most of this from scratch too. So I'll start with a short crash course. It's about 20 minutes, and it makes the rest of the meeting much easier to follow.

**Bridge:** "Here's the plan for today."

---

### Slide 1/37 · Today

**Goal:** they know what we predict, what M1 and M2 are, and what happens in this meeting.

**Say**
> First, what the whole project is about. A Portuguese bank phones clients to sell a **term deposit**: the client locks money in the bank for a fixed time and gets a better interest rate. Most people say no. Our question is: **right before each call, will this client subscribe?** If we can answer that with a score, the bank can sort its clients and call the most promising ones first.
>
> M1 was this week. I explored the data in Python and ran checks in Weka. None of that is graded code; it's the evidence for our decisions. M2 is next week: we turn the decisions we agree today into Java code with Weka.
>
> The agenda is on the right. Crash course, then the data, then twelve decisions. For each one you can agree, change or reject. Then we agree the format of the cleaned file and split the M2 work.

**Point at:** the agenda list on the right.

**Ask them:** "Any question about *what* we're predicting before we start?"

**Bridge:** "Every decision slide has the same layout, so let me show you how to read them once."

---

### Slide 2/37 · How to read the decision slides

**Goal:** they never have to guess what a label, colour or box means.

**Say**
> Every decision follows the same five steps: what's strange in the data, what we could do about it, the evidence, the option I propose, and *why*, in plain words. The "why" line is the part you need to be able to repeat at the presentation.
>
> Two labels. Green DECIDED means we already agreed. Only decision 1 is green. Orange PROPOSED means we decide today.
>
> The colours mean the same thing in every chart. Teal is subscribers, or the option I propose. Orange means "look here": unusual values or the most recent rows. Red is leakage, which I'll explain in the crash course. Grey is a baseline to compare against.
>
> And whenever a new technical word appears for the first time, there's a light-green "New word" box defining it. The glossary is the last slide.

**Bridge:** "Let's do the crash course."

---

## Crash course (8 slides)

### Divider · Crash course

**Say:** "Eight slides, about twenty minutes. Every later slide depends on these, so ask anything."

---

### Slide 3/37 · 1 · What we are building

**Goal:** a classifier is a function `predict(row) → yes/no`, learned from examples.

**Say**
> This is what the bank gave us: a table. Each row is one phone call. The columns describe the client and the call, and the last column, `y`, says whether they subscribed. These five rows are real rows from the file. There are 41,188 rows and 20 input columns; I show 8 here.
>
> Look at row 3: a 50-year-old manager, called on a mobile in August, called 4 times. She said yes. Row 1: a 56-year-old housemaid, called on a landline in May. She said no.
>
> **Classification** means: learn a function `predict(row)` that returns yes or no, using rows where we already know the answer, and then use it on new clients where we don't. It's exactly how a spam filter works: it's trained on emails people already marked as spam or not spam, then it labels new emails.
>
> As programmers, the important change is this: we don't write the if-else rules ourselves. An algorithm writes them by looking at the examples. So our job in Step 1 is to make sure the examples are **clean and honest**. If the examples are wrong, the algorithm learns wrong rules.

**Point at:** the highlighted `y` column, then rows 3 and 1.

**Ask them:** "When a new client comes in tomorrow, which column don't we have?"
→ **`y`.** "Right, and that's exactly what the model has to predict."

**If they ask**
- *"Why not write the rules by hand?"* → With 41,000 rows and 20 columns, the combinations are too many to see by eye. The algorithm finds them, and, just as important, we can *measure* how well its rules work on rows it hasn't seen.

**Bridge:** "Before we go further, let me fix some vocabulary."

---

### Slide 4/37 · 2 · Words we will use

**Goal:** instance, attribute, class, nominal, numeric, yes-rate, ARFF.

**Say**
> Data mining has its own words for things we already know.
>
> An **instance** is one row, one call. Think of it as one object. An **attribute** is a column, also called a feature. Think of a field in a class. The **class** or **label** is the one column we predict: `y`.
>
> Columns come in two types. **Nominal** means a category from a fixed list, like `job` or `contact`. It's like an `enum`. **Numeric** means a number, like `age` or `campaign`, like a `double`.
>
> I'll say **yes-rate** a lot. It means the share of rows where `y` is yes. Over the whole file it's 11.27%. When I say "unknown clients have a 5% yes-rate", I mean 5 out of every 100 said yes.
>
> On the right is **ARFF**, Weka's file format. The assignment requires it. The top is a header that declares every column and its type, like type declarations. A nominal column lists all its allowed values in curly braces, exactly like an enum. After `@data` come the rows, comma-separated. A question mark means "missing value". We'll use that in section 4.

**Point at:** the `@attribute job {...}` line, then the `?` in the last data row.

**Ask them:** "Is `month` nominal or numeric?"
→ **Nominal**: ten named values, `mar` to `dec`. "And `campaign`?" → **Numeric**, a count of calls.

**If they ask**
- *"What is Weka exactly?"* → A Java machine-learning library from the University of Waikato in New Zealand. It has a GUI called the Explorer, and an API we call from our own Java code. The assignment requires us to use the API, not just the GUI.

**Careful:** `month` has a natural order, but it's stored as nominal in the file. That's fine for our models.

**Bridge:** "Now, what does a learned model actually look like? For a decision tree, it's literally if-else."

---

### Slide 5/37 · 3 · A model is nested if-else, learned from data

**Goal:** a decision tree is if-else; a client walks down to a leaf, and the leaf's yes-rate is the client's score.

**Say**
> This is a small decision tree. Weka's version is called **J48**, and it's our Step 2 model. Start at the top: all 41,188 calls, 11.3% yes.
>
> The first question: is `nr.employed` below 5087.65? That's the number of people employed in Portugal, a national statistic. If yes, go left: 4,964 calls, and 44.5% of them said yes. If no, go right: 36,224 calls, only 6.7% yes.
>
> Then each side asks a second question: did this client say yes in the *previous* campaign, `poutcome = success`? On the left, the people who did subscribe at 72%; everyone else on the left at 36.5%. On the right, 35.2% versus 6.5%.
>
> To use the tree on a new client, you start at the top, answer the questions, and end in a leaf. The leaf's yes-rate becomes that client's **score**: the model's estimate of how likely they are to say yes. To build the call list, we sort clients by score and call from the top.
>
> The algorithm builds the tree by itself: at each step it tries the possible questions, keeps the one that best separates yes from no, splits, and repeats on each side.

**Point at:** trace one path with your finger: root → left → "poutcome = success" → 72%.

**Ask them:** "A client called when `nr.employed` is 5191, who said yes in the last campaign. Which leaf, and what score?"
→ **Right branch (5191 is not below 5087.65), then the success leaf: 35.2%.**

**If they ask**
- *"How does it choose 5087.65?"* → It sorts the values and tries cut points between them, keeping the one that separates yes from no best. "Best" is measured with information gain, which is slide 27.
- *"Why does low employment mean more yes?"* → Low employment means 2009–2010, after the financial crisis. Keep that in mind for section 8, about change over time.

**Careful:** I chose these two questions by hand so the example is readable; the *numbers* are real counts from our file. J48's real tree is much bigger and picks its own questions.

**Bridge:** "J48 isn't the only model in our results. Here are the four you'll see."

---

### Slide 6/37 · 4 · The four models in our results

**Goal:** a one-sentence mental picture of each model, and the two facts that matter later.

**Say**
> **ZeroR** ignores every column and always answers the most common class, which is "no". In code it's `return "no";`. It's the baseline: like comparing a clever algorithm against the dumbest possible one. Any real model must beat it.
>
> **J48** is the decision tree from the last slide.
>
> **Naive Bayes** looks at each column on its own. For example, "retired people say yes more often than average", "people called on a mobile say yes more often". It turns each column into odds and multiplies them together. It's called *naive* because it assumes the columns don't overlap. When two columns say the same thing, it counts that evidence twice. That matters in section 7.
>
> **Logistic regression** computes a weighted sum of the columns, like `w1·age + w2·campaign + …`, and squashes the result into a score between 0 and 1. The weights are learned. Because it multiplies actual numbers by weights, a fake value like 999 becomes a huge number in the sum and distorts it. That matters in section 4.
>
> J48 is our Step 2 model. The others are here for comparison, and in Step 3 we add a second model.

**Ask them:** "Which would be hurt more by a fake value like 999: J48 or Logistic?"
→ **Logistic**, because it uses the value in a sum. J48 only asks "is it above or below some cut point?"

**Careful:** Weka's Logistic internally turns nominal columns into 0/1 columns and fills in missing values itself. You don't need this today, but it comes back in section 4.

**Bridge:** "So how do we know if a model is any good? The first rule: never grade it on rows it has already seen."

---

### Slide 7/37 · 5 · Never grade a model on rows it has seen

**Goal:** overfitting. Only the score on unseen rows is honest.

**Say**
> We always split the data into two parts. The **training set** is what the model learns from. The **test set** is hidden until the end and used only to score it.
>
> This chart shows why. Each point is one tree. Going right, I let the tree grow bigger: the x-axis is the minimum number of rows each leaf must contain. At the far right, a leaf can hold a single row, so the tree can memorise every training row.
>
> The y-axis is a quality score called ROC-AUC. For now just remember: 0.5 is guessing, 1.0 is perfect, higher is better. I define it properly in section 1.
>
> The grey line is the score on rows the tree trained on. It climbs all the way to a perfect 1.00. The green line is the score on rows it never saw. It peaks around 0.80, at about 200 rows per leaf, and then *falls* to 0.63 as the tree grows. The tree that looks perfect on its own data is the worst on new data.
>
> That gap is called **overfitting**: learning the noise of the training rows instead of patterns that hold for new rows. It's like testing your code only with the inputs you used while debugging it. Of course it passes.

**Point at:** the right end of the chart: grey at 1.00, green at 0.63.

**Ask them:** "Why can't we choose the leaf size by trying several and keeping the one with the best *test* score?"
→ **Then the test set has influenced the model, so it's no longer unseen.** We choose settings with cross-validation on the training data, which is the next slide.

**If they ask**
- *"So should J48 use 200 rows per leaf?"* → The Weka setting is `-M`, minimum instances per leaf, default 2. Nhu will tune it in Step 2, using cross-validation, not the test file.

**Careful:** this chart was made with a scikit-learn decision tree in Python, on our data without `duration`, with an 80/20 split. It's an exploration example to show the idea; the report uses Weka numbers.

**Bridge:** "One train/test split can also just be lucky. The rubric's answer to that is 10-fold cross-validation."

---

### Slide 8/37 · 6 · 10-fold cross-validation

**Goal:** what 10-fold CV does, and what "stratified" and "seed" mean.

**Say**
> If we split once, we might get a lucky or unlucky test set. Cross-validation fixes that. Cut the data into 10 equal parts. Train on 9 parts and test on the 1 left out. That's run 1. Then leave out a different part, and so on, 10 times. Every row is tested exactly once, and we report the average of the 10 scores.
>
> In the picture, each row is one run, and the orange square is the part being tested. It moves along the diagonal, so every part gets its turn.
>
> **Stratified** means each of the 10 parts keeps the same 11.27% yes. Without it, with only 1 in 9 rows being yes, a part could end up with very few yes rows by chance.
>
> **Seed** is the random seed for the shuffle that decides which row goes into which part. It's the same idea as `new Random(1)` in Java: same seed, same parts, same results. That's how we make every run reproducible.
>
> The rubric explicitly asks for 10-fold cross-validation in Step 4.

**Point at:** the orange diagonal, then "→ average".

**Ask them:** "How many models does 10-fold CV train?"
→ **10**, one per run.

**If they ask**
- *"Then why do we also need a separate test file?"* → The assignment asks for separate training and testing files. Cross-validation on the training file is how we compare and tune models during development; the test file is the final check at the end.

**Careful:** Weka trains 10 models to *measure* performance; the model we save to a file is trained once more on the whole training set.

**Bridge:** "Now the most important danger in the whole project: leakage."

---

### Slide 9/37 · 7 · Leakage: the #1 way to fool yourself

**Goal:** two kinds of leakage, and the test question for columns.

**Say**
> **Leakage** means the model gets information during training that it won't have when it's used for real. The scores look great while we test, and then the model collapses in real life. It's like seeing the exam answers while studying: you score 10/10 on the practice test and learn nothing.
>
> There are two kinds.
>
> **Kind 1: a column contains the answer.** Some value is only known *after* the outcome. For every column we ask: *right before the call, would the bank know this?* If not, the column is leakage. In our data that's `duration`, which I'll show in section 2.
>
> **Kind 2: a preparation step peeks at the test rows.** For example, suppose we rescale `age` using the minimum and maximum of all 41,188 rows, and *then* split into train and test. The test rows helped decide the scale, so they influenced training. The effect is usually small and believable, which is why it's easy to miss. The next slide is our rule for avoiding it.

**Ask them:** "Is `month` leakage?"
→ **No**: the bank plans which month to call before calling. "And `poutcome`, the result of the previous campaign?" → **No**: the previous campaign ended before this one started.

**Bridge:** "So how do we avoid Kind 2 in our code? We sort every preparation step into one of two boxes."

---

### Slide 10/37 · 8 · Fixed rules vs learned steps

**Goal:** the test question that decides where every cleaning step goes. This is the most important slide for M2 coding.

**Say**
> Think of `map` and `reduce`.
>
> A **fixed rule** works like `map(row → row)`. It only needs the row itself. Dropping a column, replacing the code 999 with "missing": you could apply these to one row without ever seeing the rest of the file. Fixed rules go in our `Preprocessor`, **before** the split.
>
> A **learned step** needs a `reduce` over many rows first: it computes a statistic, then uses it. Filling gaps with the most common value needs a count over all rows. Rescaling needs the min and max. Choosing the best columns needs a score over all rows. Copying rare yes rows to balance the classes needs to know how rare they are. If any of these runs on the whole file before the split, the test rows leak into training.
>
> So learned steps run **inside each fold, on the training rows only**. Weka has a class for exactly this, `FilteredClassifier`. It wraps a filter and a classifier together, and in every fold it re-learns the filter from the 9 training parts, then applies it to the 1 test part.
>
> The test question, which I want you to remember: **"Could I apply this to one row without seeing the rest of the file?"** Yes: `Preprocessor`. No: inside the fold.

**Point at:** the orange test question at the bottom.

**Ask them** (two quick ones):
1. "Fill unknown `education` with the most common education. Where does it go?" → **Inside the fold**: it needs a count over rows.
2. "Rename the value `admin.` to `admin`. Where?" → **`Preprocessor`**: it needs only that row.

**If they ask**
- *"Removing duplicates compares rows with each other. Isn't that a reduce?"* → Good catch. It isn't a per-row `map`. It's in the `Preprocessor` because it doesn't compute a statistic that a model learns from; it's a data-quality fix. And it *must* happen before the split, so that a copy can't end up in both train and test.
- *"What does FilteredClassifier look like in code?"* →
  ```java
  FilteredClassifier fc = new FilteredClassifier();
  fc.setFilter(new ReplaceMissingValues());   // learned step
  fc.setClassifier(new J48());
  Evaluation ev = new Evaluation(train);
  ev.crossValidateModel(fc, train, 10, new Random(Config.SEED));
  ```

**Bridge:** "That's the crash course. Now let's look at what the data actually says."

---

## What the data says

### Divider · What the data says

**Say:** "From here on, every slide is real evidence from our file. The section numbers §1 to §10 match the sections of the notebook `eda/02_m1_analysis.ipynb`, if you want to check a number later."

---

### Slide 11/37 · The data at a glance

**Goal:** the four column groups, and 11.27% as the number everything is compared to.

**Say**
> 41,188 calls from a Portuguese bank, May 2008 to November 2010. The rows are in date order; there's no year column, the row order *is* the time order. That matters in section 8.
>
> The 20 inputs come in four groups:
> - **About the client:** age, job, marital status, education, and three credit questions: `default` (have they failed to repay a loan?), `housing` (do they have a housing loan?), `loan` (a personal loan?).
> - **About this call:** mobile or landline, month, day of week, and `duration`, the call length.
> - **History:** `campaign` is how many times we called this client in this campaign. `pdays`, `previous` and `poutcome` describe an *earlier* campaign: days since that contact, number of earlier contacts, and its result.
> - **Economy:** five national indicators, like `euribor3m`, the European interbank interest rate.
>
> On the right: 11.27% said yes. About 1 in 9. Almost every number today is compared to that.

**Point at:** the waffle: 11 teal squares out of 100.

**Bridge:** "Here's the map of what I checked, in order."

---

### Slide 12/37 · M1 in one picture

**Goal:** the ten questions, and why their order matters.

**Say**
> These are the ten questions I asked of the data, in order. First, how do we score a model? Then which columns are cheating. Then the strange values: "unknown" and 999. Then duplicates and outliers. Then repeated columns, then change over time and how to split. Then: did any of this change what Weka learns? The last box is the output: the format of the cleaned file.
>
> The order matters. We can't judge a cleaning rule until we know how to score models, so §1 comes first. And we can't remove duplicates safely until we know which column we're dropping, so §2 comes before §5. You'll see why on slide 21.
>
> The two boxes at the bottom: everything this week was Python, and it only produced evidence. The instructor allowed Python for exploration only. The graded program is Java with Weka, and that's M2.

**Bridge:** "Question one: how do we score a model? And why the obvious answer, accuracy, is wrong here."

---

## §1 How we score a model

### Divider · §1

**Say:** "Three slides. After these you'll know why we never say 'the model is 90% accurate' in our report."

---

### Slide 13/37 · Accuracy lies on this dataset

**Goal:** on a rare class, accuracy ranks models backwards. Use precision and recall of "yes".

**Say**
> Start with ZeroR, the model that always says no. Because 88.73% of the answers really are no, ZeroR is right 88.73% of the time. Its **accuracy** is 88.73%, and it finds zero subscribers. A completely useless model looks very accurate.
>
> So we count outcomes more carefully. Imagine a model that picks 5,000 clients to call. This table, the **confusion matrix**, splits all 41,188 rows four ways.
>
> The rows are reality: would the person say yes or no? The columns are our decision: call or skip.
> - Top-left, **TP = 2,000**: we called them and they said yes. Found.
> - Top-right, **FN = 2,640**: they would have said yes, but we skipped them. Missed customer.
> - Bottom-left, **FP = 3,000**: we called, they said no. Wasted call.
> - Bottom-right, **TN = 33,548**: we skipped them and they would have said no. Correct.
>
> The letters: T or F means right or wrong. P or N means predicted yes or predicted no.
>
> Now two questions a bank manager would ask.
>
> **Precision:** of the people we call, how many say yes? 2,000 out of 5,000: 40%.
>
> **Recall:** of everyone who would say yes, how many do we reach? 2,000 out of 4,640: 43.1%. The 4,640 is all real subscribers in the file. The model can't change that number, so recall's denominator is *always* 4,640 on our data.
>
> **F1** combines the two into one number, 0.415. It's low if either one is low.
>
> And **accuracy**: 2,000 plus 33,548 correct, out of 41,188, is 86.3%.
>
> So: this model's accuracy is *lower* than ZeroR's, yet it finds 2,000 subscribers while ZeroR finds none. On a rare class, accuracy ranks models backwards.

**Point at:** each of the four cells as you name it; then the 4,640 in the recall row.

**Ask them:** "A model calls 1,000 people and 600 say yes. What are its precision and recall?"
→ **Precision 600/1,000 = 60%. Recall 600/4,640 = 12.9%.** If someone divides by 1,000 for recall, point back at "recall's denominator is always 4,640".

**If they ask**
- *"So accuracy is useless?"* → It's fine when the classes are balanced, like 50/50. Here we only show it next to ZeroR's 88.73%, as a sanity check.
- *"What's the F1 formula?"* → F1 = 2·P·R / (P + R). It's the harmonic mean, which punishes imbalance: precision 100% with recall 1% gives F1 of about 2%, not 50%.

**Careful:** the most common mistake is dividing recall by FP + FN (5,640). It's TP + FN (4,640).

**Bridge:** "Real models don't output yes or no directly. They output a score, and we choose where to cut."

---

### Slide 14/37 · Scores and thresholds

**Goal:** a threshold turns scores into decisions; precision and recall trade against each other; the best threshold depends on costs.

**Say**
> A model gives every client a **score** between 0 and 1. Then we choose a **threshold**: everyone at or above it gets a call.
>
> Here are seven toy clients with scores 0.9, 0.8, 0.6, 0.4, 0.3, 0.2 and 0.1. Three of them are real subscribers, the filled dots at 0.9, 0.6 and 0.3. The shaded area is who we call.
>
> Threshold **0.25**: we call 5 people and reach all 3 subscribers. Recall 100%, precision 3 out of 5, 60%.
>
> Threshold **0.5**: we call 3 people, at 0.9, 0.8 and 0.6, and find 2 subscribers. Precision 67%, recall 67%.
>
> Threshold **0.75**: we call only 2, at 0.9 and 0.8, and find 1. Precision 50%, recall 33%.
>
> Notice that accuracy barely moves: 71%, 71%, 57%. What really changes is the trade-off. A low threshold finds everyone but wastes calls. A high threshold wastes nothing but misses people.
>
> Which threshold is best? That depends on what a wasted call costs versus what a missed customer is worth. That's a business question, and it's exactly what Step 3's cost-sensitive learning will handle.

**Point at:** the shaded region growing as the threshold moves left.

**Ask them:** "If a call costs almost nothing and each new customer is worth a lot, do we want a low or a high threshold?"
→ **Low**: call more people; wasted calls are cheap, missed customers are expensive.

**Bridge:** "So one threshold hides how good the model's *ordering* is. We want a score for the ordering itself. That's ROC-AUC."

---

### Slide 15/37 · ROC-AUC: how good is the ordering?

**Goal:** ROC-AUC is the chance that a random subscriber is scored above a random non-subscriber. Decision 0.

**Say**
> Here's the simplest way to understand ROC-AUC. Take one random subscriber and one random non-subscriber. Does the model give the subscriber the higher score? Count how often it does.
>
> In the grid, the rows are our 3 subscribers and the columns our 4 non-subscribers from the last slide. That's 12 pairs. A check mark means the subscriber won the pair.
> - The 0.9 subscriber beats all 4 non-subscribers: 4 wins.
> - The 0.6 subscriber loses to the 0.8 non-subscriber, beats the other 3: 3 wins.
> - The 0.3 subscriber beats only 0.2 and 0.1: 2 wins.
>
> 9 wins out of 12 pairs: **AUC = 0.75**. A coin flip gives 0.5; a perfect ordering gives 1.
>
> It doesn't need a threshold. It judges the whole ordering, which is exactly what a call list sorted by score needs.
>
> **PR-AUC** is the same idea but judged on the yes class only, so it's harder to look good on. Its coin-flip level is the share of yes, 0.113, not 0.5.
>
> In the table: ZeroR 0.5, J48 0.731, Logistic 0.791. Both real models clearly beat guessing.
>
> That gives **Decision 0**: we judge models by ROC-AUC, PR-AUC, and precision, recall and F1 of the yes class. Accuracy only appears next to ZeroR's 88.7%. The reason: our goal is a ranked call list, and these measures are about finding subscribers.

**Point at:** the 0.6 row with its one ✗, then "9/12".

**Ask them:** "If a model gives every subscriber a higher score than every non-subscriber, what's its AUC?"
→ **1.0**: it wins every pair.

**If they ask**
- *"Why does ZeroR get exactly 0.5?"* → It gives everyone the same score, so every pair is a tie, and a tie counts as half a win.
- *"Why is it called ROC?"* → Receiver Operating Characteristic, a name from radar engineering. The ROC curve plots recall against the false-alarm rate as the threshold moves from high to low. The area under that curve equals this pair-winning probability.
- *"Is 0.73 good?"* → It's clearly better than guessing (0.5), but not great. The feasibility run showed what it means in practice: calling the top 10% of clients by score reaches about 45% of all subscribers.

**Careful:** the table numbers are from Weka on the proposed cleaned data (version D in §9), seed 1.

**Bridge:** "Now we know how to score. Next question: is any column cheating?"

---

## §2 Leakage audit

### Divider · §2

**Say:** "One slide, one column, and the only decision we already agreed on."

---

### Slide 16/37 · One column is cheating: `duration`

**Goal:** `duration` fails the leakage test; it's dropped.

**Say**
> I asked the leakage question of all 21 columns: *right before the call, would the bank know this?* Twenty pass. One fails: `duration`, the length of the call in seconds. You only know how long a call lasted after you hang up.
>
> Left chart: yes-rate by call length. Calls under one minute: 0% yes. Over 16 minutes: 59% yes. The median call is 164 seconds for "no" and 449 seconds for "yes".
>
> Why? The cause runs backwards. A long call doesn't make people say yes. People who say yes make the call long, because signing up for the deposit takes time.
>
> Right chart: what happens to a model. Without `duration`, a pruned tree scores 0.78 ROC-AUC. With it: 0.94. And recall almost doubles, from 0.28 to 0.53. It looks like a much better model, but it's useless, because it needs information we don't have before dialling.
>
> So decision 1, already agreed: drop `duration`. We keep it only for a "leakage demo" in the report, to show we found it and understood it. The dataset's own documentation also says to discard it for a realistic model.

**Point at:** the "< 1 min: 0.0%" bar, then the jump from grey to red on the right.

**Ask them:** "Could we use `duration` to decide who to call first?"
→ **No.** We don't know how long a call will last before making it.

**If they ask**
- *"Why keep it at all?"* → For the report. Showing the with/without comparison proves we understood leakage, and it's a good opening for the presentation.

**Careful:** the right panel is from the feasibility run (scikit-learn in Python), not Weka. The report will repeat it in Weka.

**Bridge:** "Next: strange values. First, the word 'unknown'."

---

## §3–§4 Strange values

### Divider · §3–§4

**Say:** "Four slides about values that look normal but aren't: the word 'unknown' and the number 999."

---

### Slide 17/37 · "unknown" is information, not noise

**Goal:** "unknown" behaves differently, so we keep it as its own category. Decision 2.

**Say**
> There are no empty cells in this file. Missing answers are written as the word `unknown`. Lecture 3 gives three options for missing values: delete those rows, fill them with the most common value, or keep "unknown" as its own category.
>
> How to read the chart: for each column, the orange bar is the yes-rate of rows where it's unknown, the teal bar where it's known, and the dashed line is the overall 11.3%. If "unknown" were random noise, both bars would sit near the dashed line.
>
> For `default`, they don't. Clients whose default status is unknown say yes 5.2% of the time; clients with a known answer, 12.9%. That's less than half. For `education`, it goes the other way: unknown is 14.5% versus 11.1%. For `job`, `housing` and `loan`, the gap is tiny. `marital` has only 80 unknown rows, too few to matter.
>
> Now the three options.
>
> **Delete rows:** 10,700 rows have at least one unknown. That's 26% of the data. And those rows say yes at 7.3%, while the rest say yes at 12.7%. So deleting them doesn't just make the data smaller, it changes it. Think of a survey that throws away everyone who skipped a question: the people left are no longer typical.
>
> **Fill with the most common value:** for `default`, that's "no". We'd merge the 5.2% group into the 12.9% group and erase exactly the difference the model could use. Also, finding the most common value is a learned step: it needs a count over rows, so by our rule it couldn't go in the `Preprocessor` anyway.
>
> **Keep "unknown" as a category:** no code at all. Weka treats it like any other value of the column.
>
> So decision 2: keep `unknown` as its own category in every column.

**Point at:** the `default` pair of bars, far apart.

**Ask them:** "If we deleted every row with an unknown, would the yes-rate of the remaining data go up or down?"
→ **Up**: from 11.27% to 12.7%, because the deleted rows say yes less often.

**If they ask**
- *"Isn't 'unknown' just missing data? Shouldn't we write `?` like we do for 999?"* → Here the fact that the bank *doesn't know* is itself informative: those clients behave differently. Keeping it as a value lets the model use that. With `?`, Weka would treat those rows as having no information for that column.

**Bridge:** "One column deserves a second look: `default`."

---

### Slide 18/37 · Should `default` be dropped?

**Goal:** one useless value doesn't make the column useless. Decision 3.

**Say**
> `default` has three values. "no": 32,588 calls, 12.9% yes. "unknown": 8,597 calls, 5.2% yes. And "yes": only 3 calls in the whole file, and none of them subscribed.
>
> The guided worksheet hinted we might drop this column because of those 3 rows. But look at the table again: the column is really a split between "no" and "unknown", and that split is strong. Weka ranks this column 12th of 19 by how much it tells us about `y`, above `campaign`, `education` and `marital`. I'll explain that ranking in §7.
>
> So decision 3: keep `default` unchanged. The 3 "yes" rows do no harm; J48 will never build a branch for 3 rows.

**Ask them:** "Would J48 ever make a branch just for `default = yes`?"
→ **No**: 3 rows can't produce a useful split.

**Bridge:** "Now the stranger value: 999."

---

### Slide 19/37 · `pdays = 999` is a code, not a number

**Goal:** 999 means "no day count recorded": missing data in disguise. Decision 5.

**Say**
> `pdays` is the number of days since the client was contacted in an *earlier* campaign. The real values go from 0 to 27. But 96.3% of rows say 999.
>
> 999 isn't a number of days. It's a code. As programmers we'd call it a **sentinel value**, like returning −1 for "not found". If you average sentinels with real values you get nonsense. A toy example: the mean of 3, 6 and 999 is 336 days. On our data, the mean of `pdays` is 962.5 days with the 999s, and 6.0 days without them.
>
> A tree only asks "is `pdays` at most 27?", so it isn't fooled by the size of 999. But Naive Bayes and Logistic use the value itself, so 999 misleads them.
>
> Then I checked what 999 means. The documentation says 999 means "never contacted before". I cross-checked against two other columns: `previous`, the number of earlier contacts, and `poutcome`, the result of the earlier campaign. Read the table row by row:
> - 35,563 rows: `previous = 0`, `poutcome = nonexistent`. Never contacted. Consistent with 999.
> - **4,110 rows: `pdays = 999`, but `previous` is more than 0, and `poutcome = failure`.** These clients *were* contacted before. The documentation is wrong for them.
> - 142 + 1,373 rows: contacted, with a real day count.
>
> So 999 really means **"no day count was recorded"**. That's missing data, disguised as a number.
>
> One more thing from this table. Should we add a new column, "was this client contacted before"? We don't need to: `poutcome` already says it. `poutcome = nonexistent` matches `previous = 0` on all 41,188 rows. A new column would just copy it, and Naive Bayes would count the same evidence twice. That's decision 5: no new column.

**Point at:** the highlighted 4,110 row.

**Ask them:** "Why can't we use `pdays ≠ 999` as our 'contacted before' flag?"
→ **It would miss the 4,110 clients who were contacted but have no day count.**

**If they ask**
- *"Who records a contact without the date?"* → We can't know. The pattern is that the day count was recorded for all 1,373 earlier successes but only 142 of 4,252 failures. Possibly the bank kept follow-up details mainly for successful contacts. That's a guess; the data only shows the pattern.

**Careful:** this is a good "creativity" point for the report: we showed, with evidence, that the dataset documentation is wrong.

**Bridge:** "So what should we do with 999? I tested three options in real Weka."

---

### Slide 20/37 · Three ways to fix 999, tested in real Weka

**Goal:** 999 → missing beats the raw data on every seed; binning does nothing. Decision 4.

**Say**
> Three options for `pdays`:
> 1. Leave it as it is, 999 as a number.
> 2. Bin it into three groups: none, 0–6 days, 7 or more days.
> 3. Replace 999 with `?`, Weka's missing value, and keep the real 0–27 values as numbers.
>
> For each option I ran J48 with full 10-fold cross-validation, five times with five different seeds. Each dot is one of those runs. The spread within a row is just luck: which rows happened to land in which fold.
>
> Think of timing a program five times. The times jitter a bit. You only believe a speed-up if it's bigger than the jitter.
>
> Top row, raw: 0.698 to 0.711. Middle, bins: 0.695 to 0.710. Same range: binning does nothing. Bottom row, 999 → missing: 0.729 to 0.732. Its *worst* run beats the raw data's *best* run. That's a real improvement, not luck. For Naive Bayes (0.775) and Logistic (0.791), none of the options changed anything.
>
> So decision 4: replace 999 with missing, `?`, and keep `pdays` numeric for the real values. It's honest, because the value really is unknown, and J48 improves on every seed. And writing `?` is a fixed rule: it needs only that row.
>
> A lesson I learned here: my first idea was the bins. They sounded clever and did nothing. Test the options; don't pick the one that sounds smartest.

**Point at:** the gap between the top row's rightmost dot (0.711) and the bottom row's leftmost dot (0.729).

**Ask them:** "Suppose one binning run had scored 0.715, better than raw's best. Would that prove binning works?"
→ **No.** One lucky run isn't enough. Binning's range overlaps raw's range; we need a consistent improvement across seeds.

**If they ask**
- *"Isn't writing `?` the same as imputing?"* → No. *Marking* replaces a fake code with an honest "unknown", using only that row. *Imputing* would fill the `?` with a value computed from other rows, which is a learned step, done inside each fold. Weka's Logistic does that by itself.
- *"You said trees don't care about 999. So why does J48 get better?"* → Trees aren't fooled by the *size* of 999, but the coding changes which questions J48 picks. With 999 as a number, "pdays ≤ 27?" is an attractive split that mostly repeats what `poutcome` already says. With `?`, J48 discounts the column by how many values are missing, so it uses other columns instead. That's a plausible explanation; what we actually *proved* is the measurement: better on all five seeds.

**Bridge:** "Next section: duplicate rows and outliers."

---

## §5–§6 Duplicate rows and outliers

### Divider · §5–§6

**Say:** "Three slides. One about the order of the cleaning rules, which is a real trap, and two about outliers."

---

### Slide 21/37 · Duplicates: the order of the rules changes the answer

**Goal:** remove the 12 true duplicates *before* dropping `duration`. Decisions 6 and 11.

**Say**
> If the same row is in both the training and the test set, the model is tested on a row it memorised. That's a free answer, so we remove exact duplicates before splitting.
>
> How many? Comparing all 21 columns, there are 12 exact duplicates. For example, rows 1265 and 1266 are identical in everything, down to a call length of 124 seconds and the same-day interest rate.
>
> Now the trap. Look at the bottom row. If we drop `duration` *first* and then look for duplicates, 1,784 rows suddenly look duplicated. Why? Two *different* calls to similar clients on the same day can be identical in every column except call length. Once call length is gone, they look the same, and deduplicating would delete real calls.
>
> So the order matters: remove exact duplicates first, while `duration` is still there, then drop `duration`. That's decisions 6 and 11.
>
> Removing 12 rows is 0.03% of the data. It didn't change any score: J48 went from 0.698 to 0.705, which is inside the seed jitter from the last slide. We do it for correctness, not for score.

**Point at:** the red box: "1,784 rows now look duplicated".

**Ask them:** "Two calls with the same client details on the same day, one lasting 90 seconds and the other 300. Duplicates?"
→ **No**: they are two different calls.

**If they ask**
- *"Could the 12 be two different people who happen to be identical?"* → There's no client ID, so maybe. But matching on all 21 values, including call length in seconds, is very unlikely by chance. Either way, the effect of 12 rows is negligible; the leakage risk isn't.

**Careful:** without `duration`, 237 input patterns appear with *both* answers: rows that look identical, where one person said yes and another said no. No model can be 100% right on them. Mention it in the report as a natural limit.

**Bridge:** "Next: outliers. First, how to read a box plot, which is from Lecture 2."

---

### Slide 22/37 · Reading a box plot: `age`

**Goal:** Q1, Q3, IQR, the 1.5 × IQR fence. The rule flags; it doesn't judge.

**Say**
> Sort all 41,188 ages from youngest to oldest. **Q1** is the age a quarter of the way up: 32. So a quarter of clients are 32 or younger. The median is 38. **Q3** is three quarters of the way up: 47. The box covers the middle half of clients, from 32 to 47.
>
> The **IQR**, interquartile range, is the width of the box: 47 − 32 = 15 years.
>
> The **1.5 × IQR rule** draws a fence at Q3 + 1.5 × IQR = 47 + 22.5 = 69.5. Anything above the fence is called an **outlier**: a value far from most others. There are 469 ages above 69.5, up to 98. Those are the orange dots.
>
> Important: the rule is a *flag*, not a verdict. It says "look at these". It doesn't say they are wrong. The next slide is what happened when we looked.

**Ask them:** "For `campaign`, Q1 = 1 and Q3 = 3. Where's the fence?"
→ **3 + 1.5 × 2 = 6.** Anything above 6 calls is flagged: 2,406 rows, up to 56 calls.

**Careful:** the lecturer's hand method for quartiles (split the data into four parts and take medians) can differ slightly from the software. With 41,000 rows the difference is negligible.

**Bridge:** "So are these outliers mistakes?"

---

### Slide 23/37 · Outliers: rare is not the same as wrong

**Goal:** the flagged values are real clients. Keep them. Decisions 9 and 10.

**Say**
> Left chart: yes-rate by age group. Most groups are near the overall 11%. But the 60+ group, which contains all 469 flagged ages, says yes 39.6% of the time. The highest of any group. If we removed the "outliers", we'd remove our best customers.
>
> Right chart: yes-rate by the number of calls in this campaign. It falls steadily, from 13% after one call to 3.1% after 11 or more. The values above 6 are flagged, but they're real: an automatic dialler can easily call someone 56 times.
>
> So decisions 9 and 10: keep `age` and `campaign` as they are. They're real clients, not typing errors. And J48 only compares values against cut points, so extreme values can't distort it.
>
> One caveat for the report about `campaign`. It's counted at the *last* call to that client. And the bank stops calling once someone says yes. So people who said yes early automatically have low counts. Part of this falling curve comes from how the data was recorded, not from "calling more makes people say no".

**Point at:** the orange 60+ bar on the left.

**Ask them:** "So when *would* we remove an outlier?"
→ **When it's impossible or clearly an error**, like an age of 250 or a negative number of calls. Not just because it's rare.

**If they ask**
- *"Won't extreme `campaign` values hurt Logistic?"* → They can affect models that use the values in a sum. If our Step 3 model is one of those, we rescale inside the fold. It's not a reason to delete real rows.

**Bridge:** "Next section: columns that repeat each other, and which columns are useful at all."

---

## §7 Repeated and useful columns

### Divider · §7

**Say:** "Five slides. Two tools from Lecture 3, correlation and χ², plus information gain, which is how decision trees choose their questions."

---

### Slide 24/37 · Correlation r: do two columns move together?

**Goal:** what r means, and why near-copies matter for Naive Bayes.

**Say**
> **Correlation**, written r, measures whether two numeric columns move together. It runs from −1 to 1. Near 0: unrelated. Near 1: when one goes up, the other goes up almost exactly. Near −1: when one goes up, the other goes down.
>
> These three plots are an illustration, not our data. Left, r = 0: a cloud with no direction. Middle, r = 0.5: a loose upward trend. Right, r = 0.97: almost a straight line. If you know one column, you nearly know the other.
>
> Two columns with r close to 1 are **redundant**: near-copies. For J48 that's fine: it picks one and ignores the other. For Naive Bayes it's a problem: it treats every column as separate evidence, so it counts the same fact twice and becomes overconfident.

**Ask them:** "Height in centimetres and height in inches: what's r?"
→ **1.0.** And Naive Bayes would count "tall" twice.

**Bridge:** "Our five economic columns are exactly this kind of near-copy."

---

### Slide 25/37 · Our five economic columns are near-copies, and a calendar

**Goal:** the five indicators are redundant and mostly encode *when* a call happened.

**Say**
> Left: correlations between the five economic columns. Darker means a stronger correlation. `euribor3m` and `emp.var.rate`: 0.97. `euribor3m` and `nr.employed`: 0.95. `emp.var.rate` and `nr.employed`: 0.91. Three of the five are near-copies. Consumer confidence, `cons.conf.idx`, is the odd one out.
>
> Second fact. These are national statistics: one value per day, month or quarter. So everyone called in the same period gets exactly the same values. In 41,188 rows, the five columns together take only **375 different combinations**. `nr.employed` has just 11 values.
>
> Right chart: yes-rate for each of those 11 values. The high values, the teal bars, come mostly from the older rows, before the crisis: 3 to 13% yes. The low values, orange, come mostly from the newest rows, 2009 to 2010: 35 to 57% yes.
>
> So these columns mostly tell the model *when* a call happened, not *who* was called. That's fine for prediction, but we must say it honestly in the report, and it connects to the drift section.

**Ask them:** "If every call in the same week has the same `euribor3m`, what is that column really telling the model?"
→ **When the call happened.**

**Careful:** quarterly figures like employment may be published late. So "known before the call" is mostly, not completely, true. That's a limitation for the report.

**Bridge:** "Correlation works for numbers. For categories, Lecture 3 uses the χ² test. Let's do one by hand."

---

### Slide 26/37 · χ² by hand: is `contact` related to `y`?

**Goal:** the χ² idea: compare real counts with "no-effect" counts. (Skip if short on time.)

**Say**
> Question: does it matter whether we call a mobile or a landline?
>
> The idea: if contact type didn't matter, both rows would have the same 11.27% yes. The counts we'd see in that "no-effect" world are the **expected** counts, E. χ² measures how far the **observed** counts, O, are from them.
>
> Step 1, expected counts: E = row total × column total ÷ N. For cellular-yes: 26,144 × 4,640 ÷ 41,188 = 2,945.2. That's what we'd expect if contact didn't matter. We actually observed 3,853. The grey numbers in brackets are the expected values for all four cells.
>
> Step 2: each cell adds (O − E)² ÷ E. The four cells give 279.8 + 35.5 + 486.3 + 61.7 = **863.3**.
>
> Step 3: compare with the χ² table. A 2×2 table has 1 degree of freedom. The table value at p = 0.001 is 10.83.
>
> Step 4: 863.3 is far bigger than 10.83. If contact really didn't matter, a value above 10.83 would happen by chance only once in a thousand times. So contact and `y` are clearly related: cellular 14.7% yes, telephone 5.2%.

**Ask them:** "If cellular and telephone both had exactly 11.27% yes, what would χ² be?"
→ **0**: observed would equal expected in every cell.

**Careful:** χ² tells us the two are *related*; the yes-rates tell us *how much*. With 41,000 rows, even small differences give big χ² values, so always look at the rates too. This is exactly the Lecture 3 method, so it's also good midterm practice.

**Bridge:** "One more tool, the one decision trees use to choose their questions: information gain."

---

### Slide 27/37 · Information gain: does knowing a column make `y` easier to guess?

**Goal:** entropy = uncertainty in bits; information gain = how much a column reduces it. (Skip if short on time; keep slide 28.)

**Say**
> **Entropy** measures how uncertain we are about `y`, in bits. 0 bits means we already know the answer. 1 bit means a fair coin flip, the most uncertain a yes/no question can be. Our `y` is 11% yes, so it's fairly predictable: 0.508 bits. Think of 20 Questions: bits measure how much guessing is left.
>
> Now split the clients by `poutcome`:
> - "nonexistent", never contacted before: 35,563 clients, 8.8% yes. Fairly predictable: 0.431 bits.
> - "failure": 4,252 clients, 14.2% yes: 0.590 bits.
> - "success": 1,373 clients, 65.1% yes: 0.933 bits. This group is actually *more* uncertain, because 65% is close to a coin flip. But it's small.
>
> Take the average uncertainty, weighted by group size. The big "nonexistent" group counts the most. The result is 0.464 bits.
>
> **Information gain** = before minus after = 0.508 − 0.464 = **0.044 bits**. That's exactly what Weka reports for `poutcome`. A decision tree uses this idea: at each node, it asks the question with the biggest gain.

**Ask them:** "A column that splits clients into groups that *all* have 11.27% yes. What's its information gain?"
→ **0**: knowing it doesn't change our uncertainty at all.

**Careful:** strictly, J48 uses **gain ratio**: information gain divided by a penalty for columns with many values. Otherwise a column like `job`, with 12 values, would win just by having many branches. Same idea, with a correction.

**Bridge:** "Weka computes this for every column. Here's the ranking."

---

### Slide 28/37 · Which columns carry the most information?

**Goal:** the ranking, and why we still don't drop columns now. Decision 7.

**Say**
> This is Weka's information-gain ranking for every column, on the proposed cleaned data.
>
> The top five are all the economic columns, the "calendar" from slide 25. Then `poutcome`, `month` and `previous`. At the bottom, `housing`, `loan` and `day_of_week` carry almost nothing. And `pdays` scores 0 once 999 is missing: its real day counts add nothing beyond what `poutcome` already says.
>
> So it's tempting to say: let's delete the bottom columns, and maybe some of the near-copy economic columns, right now. But this ranking was computed on *all* rows, including future test rows. Choosing columns based on it is a learned step, Kind 2 leakage from slide 9.
>
> So decision 7: keep all five economic columns in the cleaned file. Selecting columns is a fair idea, but it belongs in Step 3, done properly inside each fold, where we can also measure whether it helps.

**Point at:** the five orange bars at the top, then the near-zero bars at the bottom.

**Ask them:** "Why can't we just delete `housing` and `loan` now, since they're almost 0?"
→ **Choosing columns from a ranking over all rows is a learned step. It goes inside the fold, in Step 3.**

**If they ask**
- *"Is a column with low gain useless?"* → Not necessarily. Information gain looks at one column at a time; a column can still help in combination with others. That's another reason to let Step 3 test it properly.

**Bridge:** "Next: the world changed while this data was being collected."

---

## §8 Change over time, and the split

### Divider · §8

**Say:** "Two slides: the data changes a lot over time, and that decides how we split train from test."

---

### Slide 29/37 · The world changed during the data

**Goal:** drift: the yes-rate rises from 2% to 52% across the file.

**Say**
> Remember, the rows are in date order. I cut the file into 20 slices of about 2,059 calls each, oldest on the left. Top chart: yes-rate in each slice. Bottom chart: the average interest rate, `euribor3m`, in the same slices.
>
> For most of the file, 2008, the yes-rate is 2 to 7%. Then the interest rate drops, from about 4.9% to 0.8%, which is the 2008 financial crisis and what came after. In the newest slices, the yes-rate climbs to 40% and 52%.
>
> This is called **drift**: the link between the inputs and the outcome changes over time. It matters because a real model is trained on the past and used on the future. If the world changes, the model quietly breaks.
>
> The orange bars are the last 20% of rows. Keep them in mind for the next slide.
>
> And I used two separate charts on purpose. Putting both lines on one chart with two y-axes can make them look linked even when they're not.

**Point at:** the jump in the orange bars at the right; the drop in the interest-rate line.

**Ask them:** "A model trained on 2008 rows, with about 5% yes, is used in 2010, where 40% say yes. Will it predict too many yes or too few?"
→ **Too few**: it learned that yes is rare.

**Careful:** the chart shows the yes-rate and the interest rate move together; it doesn't prove why. The bank may also have changed whom it called. Don't claim a cause.

**Bridge:** "So should our test set be the newest rows, or a random sample?"

---

### Slide 30/37 · How to cut train from test

**Goal:** stratified random 80/20 split, seed 1; the date split is a separate experiment. Decision 8.

**Say**
> Two ways to split.
>
> **Date split**: the oldest 80% of rows for training, the newest 20% for testing. That sounds realistic, but look at the left pair of bars: training would have 6.4% yes and test 30.8%. We'd mostly be testing how much the crisis changed things, not how good the model is.
>
> **Stratified random split**: shuffle, then cut 80/20 so both files keep 11.3% yes. That's the right pair of bars. It's also exactly how the 10-fold cross-validation the rubric asks for works, so our test file matches our CV.
>
> In the feasibility run, Logistic scored 0.79 with random splitting and 0.75 with the date split. A pruned tree dropped from 0.78 to 0.66.
>
> So decision 8: stratified random 80/20, seed 1. We use the date split only in a separate drift experiment, a stretch goal after the midterm: "Would a 2008 model survive 2010?"
>
> And one honest limitation for the report: because the random split mixes all years, our scores are a bit optimistic for future campaigns.

**Ask them:** "What does 'optimistic' mean here?"
→ **The model has seen some 2010 rows in training, so 2010 test rows are easier for it than truly unseen future calls.**

**If they ask**
- *"Isn't the date split more realistic?"* → Yes, and that's why we keep it as the drift experiment: an extra result and a strong creativity point. The main results use the random split, so they're comparable with 10-fold CV.
- *"Why 80/20 and seed 1?"* → 80/20 is a common default. One fixed seed, `Config.SEED`, means anyone who reruns our program gets the same files.

**Bridge:** "Last check: did any of these cleaning rules actually change what Weka learns?"

---

## §9 Did the cleaning change anything?

### Divider · §9

**Say:** "Two slides. The answer is 'mostly no', and that's fine."

---

### Slide 31/37 · Before / after, in real Weka

**Goal:** only one rule changed a score; cleaning is mainly about honesty.

**Say**
> I made four versions of the data, saved each as ARFF, and ran four Weka models with 10-fold CV:
> - **A**: raw, minus `duration`.
> - **B**: A, plus the 12 duplicates removed.
> - **C**: B, with `pdays` in bins.
> - **D**: B, with 999 → `?`. This is the proposal.
>
> Read the chart one model at a time. **ZeroR** is 0.5 in every version, as it should be. **Naive Bayes** and **Logistic** sit in the same place in every version. **J48** is the only one that moves, and only in version D: 0.731, the green diamond.
>
> So removing duplicates and binning change nothing measurable. Only 999 → missing moves a score, and only for J48. That's exactly why we chose that option.
>
> This is a normal result. J48 already copes with most of these problems. Cleaning is first about an honest, correct dataset; better scores are a bonus.

**Point at:** the J48 row: three grey markers close together, green diamond to the right.

**Ask them:** "Removing duplicates didn't change any score. Why do it anyway?"
→ **Correctness**: a copy in both train and test is a free answer. The principle matters even when the effect is small.

**Careful:** for the report, show all twelve decisions, including the ones where we tested a change and chose *not* to make it. A chapter that shows only three small rules looks thin; the tested "no change" decisions are the evidence of real analysis.

**Bridge:** "ROC-AUC isn't the whole story. Here's the same run with other measures."

---

### Slide 32/37 · Beyond ROC-AUC (version D)

**Goal:** the accuracy trap in real results; cost-sensitive learning is Step 3. Decision 12.

**Say**
> Same four models, on version D.
>
> Look at accuracy first. ZeroR 88.7%, J48 89.9%, Logistic 90.0%. Barely above ZeroR. And Naive Bayes has the *lowest* accuracy, 81.1%, but the *highest* recall: it finds 63% of subscribers. J48 and Logistic find only about a quarter. The accuracy trap again, on real results.
>
> Why do J48 and Logistic find so few? Because of the default threshold of 0.5: they only say yes when they're quite sure. That's what **cost-sensitive learning** fixes: we tell the model that a missed customer costs more than a wasted call, and it lowers its threshold. That's Step 3.
>
> The last column is how long the whole 10-fold CV took. Naive Bayes is fastest at 1.8 seconds; Logistic is slowest at 28.5. The rubric asks us to report run time, so this matters in Step 4.
>
> Decision 12: no rebalancing in the cleaned file. Rebalancing means copying yes rows until the classes look even. It learns from the data, so it would have to happen inside each fold, and if we did it in the file it would make the test set unrealistic. We handle the rare yes class with costs in Step 3 instead.

**Ask them:** "If we had to find as many subscribers as possible today, with no tuning, which model would we use?"
→ **Naive Bayes**: recall 0.63.

**If they ask**
- *"So Naive Bayes is the best model?"* → Not necessarily. These numbers are at the default threshold. Its ranking quality, ROC-AUC 0.774, is a bit below Logistic's 0.791. Once we tune thresholds with costs, the ranking matters more than the default recall.
- *"Why is J48 worse than Logistic at ranking?"* → Its default leaves can contain as few as 2 rows: the overfitting picture from slide 7. Nhu will try larger minimum leaf sizes (`-M`) in Step 2.

**Careful:** the time column is for the whole 10-fold CV. Step 4 must report the time to *build* a model and the time to *predict* separately.

**Bridge:** "That's all the evidence. Here's what it adds up to: the cleaned file."

---

## §10 Handoff to M2

### Divider · §10

**Say:** "Three slides: the cleaned file, the decisions to vote on, and who does what next week."

---

### Slide 33/37 · The cleaned file: four rules, in this order

**Goal:** the exact rules Nhi implements, and the file Nhu builds on.

**Say**
> This is everything the `Preprocessor` does, in this order:
> 1. Remove the 12 exact duplicates, on the raw rows: 41,188 rows become 41,176.
> 2. Drop `duration`: 21 columns become 20.
> 3. Replace 999 in `pdays` with `?`: 39,661 values are marked.
> 4. Stratified 80/20 split with seed `Config.SEED`: about 32,941 training rows and 8,235 test rows.
>
> All four are fixed rules from crash-course slide 8, so they're safe before the split.
>
> Everything else stays exactly as it is in the raw file: the "unknown" values, `default`, the outliers, all five economic columns.
>
> One technical detail for Nhi and Nhu. Both ARFF files must share **one header** that lists every allowed value, even `default = yes`, which has only 3 rows and might land in only one file. Like an enum: if the training file and the test file declare different value lists, Weka treats them as different types and refuses to evaluate.
>
> This is the contract in `docs/data-contract.md`. Nhu's evaluation code depends on these column names and types. Once we agree it, nobody changes it without telling the team.

**Ask them** (to Nhu): "What's the name of the class attribute, and how does our code find it?"
→ **`y`, looked up by name (`Config.CLASS_ATTRIBUTE`), never assumed to be the last column.**

**If they ask**
- *"Why 39,661 and not 39,673?"* → 39,673 rows have 999 in the raw file; the 12 duplicates removed in step 1 also had 999.

**Bridge:** "Now let's decide."

---

### Slide 34/37 · Decide today

**Goal:** agree, change or reject decisions 2–12, and record the result.

**How to run it**
1. Go row by row. Read the proposal and its "because" out loud.
2. Ask: *"Any objection? Anything still unclear?"* Wait a few seconds; silence isn't always agreement.
3. Mark it: **Agree**, **Change** or **Reject**.
4. If someone wants a change, the bar is the same as for the proposal: a reason based on the data or the assignment. Write down the alternative and who will check it with data, and by when.
5. If everyone agrees quickly, ask one of them to explain the "because" back in their own words for one or two rows. That's the real test for the presentation.

**Say** (to open)
> These are the eleven proposals we haven't agreed yet. For each one I'll read it, and you tell me agree, change or reject. If you want to change one, that's good, but bring a reason, the same way each proposal has evidence behind it.

**Also agree today**
- The cleaned file format in `data-contract.md`.
- The cost numbers for Step 3: how much a call costs versus what a subscription is worth. If nobody has numbers yet, assign an owner and a deadline.

**After the meeting:** mark agreed rows DECIDED in `docs/decisions.md`, and write the meeting into `docs/meetings.md`.

**Bridge:** "Last slide: who does what next week."

---

### Slide 35/37 · After today: M2 (Oct 19–25)

**Goal:** everyone leaves knowing their first task.

**Say**
> **Nhi:** implement the agreed rules in `Preprocessor.java` and write `train.arff` and `test.arff`. Before reading my worked notebook `02`, please work through the guided worksheet `01_eda.ipynb` yourself. At the presentation, each of us has to answer Step 1 questions, and doing the worksheet is the fastest way to own this material.
>
> **Nhu:** Step 2. J48 in `ModelFactory`, and the `Evaluator`. Also still open from M1: compare five classifiers in the Weka Experimenter, and repeat the before/after check in Java.
>
> **Me:** Step 3, the second model with cost-sensitive learning. Plus the command-line program, `ModelIO`, and reviewing every pull request. I'll also update `decisions.md` after today.
>
> Target: the code is feature-complete by October 25. The week after is the midterm, November 1, so that week is fixes only.

**Ask them:** have each person say their first task in one sentence.

**Close**
> Thanks. If anything from today stops making sense while you're coding, message me before you guess. Guessing a data decision is exactly the kind of mistake that's hard to spot later.

**Careful:** the course code for the report cover is still open: the project PDF says IT160IU, the lab reports say IT132IU.

---

## Backup slides

### Backup: likely questions

Use only during Q&A. The answers on the slide are short; fuller versions are in the per-slide "If they ask" sections above:
- Unknown rows → slide 17.
- `?` vs imputing → slide 20.
- "Cleaning barely moved scores" → slide 31.
- Economic columns from the future → slide 25.
- 80/20 and seed 1 → slide 30.
- J48's high accuracy and low recall → slide 32.

### Glossary

Keep it open during the meeting, or send it to them afterwards.

---

## Extra questions you might get

**"Why J48? Isn't there something better?"**
> J48 is the Step 2 algorithm in our plan, and the instructor approved it. It's also easy to explain, because it's if-else. Step 3 adds a second, stronger model, and we compare them.

**"Isn't using Python against the rules?"**
> The instructor allowed Python for exploration: analysis and charts. The program that produces the graded files and models is Java with Weka.

**"Are the scikit-learn numbers the same as Weka's?"**
> Close, but not identical: they're different implementations. That's why the report uses Weka numbers only. The scikit-learn numbers (the feasibility run, the overfitting chart) were for exploring.

**"What about SMOTE, or other balancing tricks?"**
> They create or copy rows based on the data, so they're learned steps and would have to run inside each fold. We chose cost-sensitive learning instead, because it keeps the test data realistic and connects directly to the business question: what does a call cost, and what is a customer worth?

**"Why don't we normalise the numbers?"**
> J48 doesn't need it: it only compares values against cut points. If our Step 3 model needs it, we do it inside the fold with a `FilteredClassifier`.

**"How does all this earn points in Step 1?"**
> The rubric gives points for cleaning and preparing the data, and for data analysis. Our strongest case is that every decision is backed by evidence, including the options we tested and rejected, plus one finding that the dataset documentation is wrong about `pdays`.

**When you don't know the answer**
> "Good question. I'm not sure. Let me check the notebook and get back to you."
Then write it down. That's better than guessing, and it's exactly the attitude we want in the project.

---

## The one-minute summary of M1

If someone, including the lecturer, asks you to summarise Step 1:

> We predict, right before each call, whether a client will subscribe, so the bank can call the most promising clients first. Only 11% say yes, so we judge models by ROC-AUC and recall, not accuracy. We dropped `duration` because it's only known after the call. We kept "unknown" as a category because those clients behave differently, and we showed that `pdays = 999` means "not recorded", not "never contacted", so we mark it as missing; that's the one change that measurably improved J48. We removed 12 exact duplicates before dropping `duration`, kept real outliers like the over-60s, and left column selection and class balancing to Step 3, inside the cross-validation folds, to avoid leakage. The data drifts strongly over time, so we use a stratified random split for the main results and a date split as a separate experiment.
