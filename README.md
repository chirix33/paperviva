# PaperViva

A finished paper does not show how well its author understands it. PaperViva reads a research paper, interviews the author about their own part of it, and reports what they explained and what remains open.

It is a working prototype that runs on your own computer.

## How it works

1. **Read.** A language model picks out the paper's claims, evidence, decisions, procedures and conditions, and what each claim depends on. Every statement keeps a quotation, and code checks that the quotation is really in the paper. The result is a knowledge graph.
2. **Plan.** Code works out which claims lose their support if a decision is taken away. Decisions that the main claims rest on come first in the interview.
3. **Ask.** Fixed rules choose the topic and the next move: ask for an explanation, for a reason, or where a choice could fail, then follow up or move on. The language model only words the question and reads the answer. For every question, you can see why it was asked.
4. **Report.** The report quotes the author's own words. It also shows which of their points we did not find in the paper.

**An example.** A paper gives two workflows the same 100 tasks and counts tasks that ran out of time as failures. Workflow A wins, 80 to 72. Without that way of counting, B would win, 90% to 82%. So the choice decides the result, and PaperViva asks about it first: "What does counting every assigned task tell us about the two workflows?"

## Try the example

You need Python 3.11 or later. This example is invented. It needs no key, costs nothing and sends nothing.

Windows (PowerShell):

```powershell
git clone https://github.com/chirix33/paperviva.git
cd paperviva
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m paperviva.web
```

macOS or Linux:

```bash
git clone https://github.com/chirix33/paperviva.git
cd paperviva
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m paperviva.web
```

It prints two links. Open the full link, because the address alone does not work.

- **organiser** shows the graph, the planned questions and the report.
- **author** shows the interview only, and the report once it is over.

To follow the example interview, open the author link, type any name and tick:

| Part of the paper | Tick |
|---|---|
| How completion was counted | I chose how it was done |
| How the test was set up | Not my part |
| What the completion results show | I worked out what the results mean |
| What the timeout results show | I worked out what the results mean |

Then press "Fill in the example answer" at each question, and the button it names. After 8 questions you see the report. No AI model is connected here, so PaperViva cannot read other answers. If you tick something else, some questions have no example answer. Press "Skip" there.

## Use your own paper

1. Get a key from [OpenRouter](https://openrouter.ai/keys), the service that runs the language models.
2. Copy `.env.example` to `.env` and put your key in it.
3. Start PaperViva as above, open the **organiser** link and choose **All papers**.
4. Add a PDF, or connect alphaXiv and pick a paper from your library there.

Reading a paper often takes 3 to 6 minutes. Our papers cost 7 to 12 US cents to read, and an interview 2 to 4 cents. PaperViva stops at 0.50 dollars for reading a paper and 1 dollar for its interview. You can change both limits with `--read-stop` and `--stop`.

**What works:** PDFs with real text that report the authors' own study with numbers, such as experiments, measurements or surveys. PaperViva refuses scans. It reads the text, the captions and the numbers in tables, but it does not look at figures.

## What is sent, and where

- PaperViva shows its pages on your computer only. Papers, interviews and reports are saved there, in `papers/` and `runs/`.
- With a key, the text of the paper and the answers go through OpenRouter to the companies that run the models: DeepSeek on CoreWeave to read papers, and Qwen on Modal for interviews. PaperViva asks before it sends anything. Each request asks them not to keep the text and not to train on it.
- `runs/` also holds a log of every request, including the paper and the answers. Keep that folder private.
- The alphaXiv connection is optional. PaperViva only lists your library and reads the paper you pick. Your sign-in is saved in the folder `.paperviva` in your user folder, and "Disconnect" deletes it.

## What it does not do

- It does not judge who did the work, how much effort they put in, whether they used AI, or whether they are honest.
- It is not an exam. We have not yet studied how well the report reflects what a person understands, so do not use it to decide about anyone.
- The language models make mistakes. Look through the graph before an interview, and read the quotations in the report.

## Run the tests

They need no key and no internet connection.

```powershell
.venv\Scripts\python -m pytest -q
```

On macOS or Linux, use `.venv/bin/python -m pytest -q`.

## Where things are

| Path | What it holds |
|---|---|
| `paperviva/document.py`, `reader.py` | From a PDF to a checked graph |
| `paperviva/importance.py` | Which decisions and claims matter most |
| `paperviva/interview.py`, `interviewer.py` | The rules for the next move; the wording and reading by the model |
| `paperviva/papercheck.py`, `report.py` | Comparing the answers with the whole paper; the report |
| `paperviva/llm.py` | The only place that calls a language model |
| `paperviva/web.py`, `web/` | The pages |
| `examples/workflow/` | The invented example. [walkthrough.md](examples/workflow/walkthrough.md) shows every step |

Comments such as "spec 7.2" or "ruling T1" point to our design notes, which are not in this repository.

## Licence

[MIT](LICENSE)
