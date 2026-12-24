# Noor's example, step by step

Written by `replay.py`. Every ranking, move and report line below was worked out by the code.

## 1. What matters in the paper

| Statement | Type | Tier | Why |
|---|---|---|---|
| A had a higher completion rate than B across all assigned tasks. | Claim | P1 | This is the headline claim C1 itself. |
| A timed out less often than B. | Claim | P2 | This is the secondary claim C2 itself. |
| Count every assigned task, including timeouts. | Decision | P1 | Without this, the headline claim C1 has no support. Changing it reverses C1: A 80/98 = 81.6%; B 72/80 = 90%. |
| Both workflows ran on the same 100 tasks with a 60-second limit. | Condition | P1 | Without this, the headline claim C1 has no support. Without this, the secondary claim C2 has no support. |
| Run both workflows on the tasks. | Procedure | P1 | Without this, the headline claim C1 has no support. Without this, the secondary claim C2 has no support. |
| A completed 80 of 100 tasks. | Evidence | P1 | Without this, the headline claim C1 has no support. |
| B completed 72 of 100 tasks. | Evidence | P1 | Without this, the headline claim C1 has no support. |
| A timed out on 2 tasks. | Evidence | P2 | Without this, the secondary claim C2 has no support. |
| B timed out on 20 tasks. | Evidence | P2 | Without this, the secondary claim C2 has no support. |
| The study covered one region. | Limitation | P2 | It is attached to C1 (P1). It ranks one tier below the best of these, and P4 at lowest. |

## 2. Noor's topics and plan

| Order | Topic | Tier | Questions are about | Types, in order | Share |
|---|---|---|---|---|---|
| 1 | How completion was counted | P1 | Count every assigned task, including timeouts. | explain, critique, justify | 5 |
| 2 | What the completion results show | P1 | A had a higher completion rate than B across all assigned tasks. | critique, justify, explain | 5 |
| 3 | What the timeout results show | P2 | A timed out less often than B. | critique, justify, explain | 4 |

The plan is 14 questions. Noor is told: up to 15.

## 3. The interview

| Turn | Topic | Move | Rule | Question | Answer | Used | Pool |
|---|---|---|---|---|---|---|---|
| 1 | How completion was counted | ask (explain) | 4: open the next guaranteed topic | What does counting every assigned task tell us about the two workflows? | A completed 80% and B completed 72%. *(answer)* | 1 | 0 |
| 2 | How completion was counted | probe (explain) | 2: something was missing from the last answer | How do timed-out tasks affect that comparison? | We count timeouts because we care about every assigned task. Excluding them removes more failures from B, so B would come out ahead. *(answer)* | 2 | 3 |
| 3 | What the completion results show | ask (critique) | 4: open the next guaranteed topic | When might this result not hold somewhere else? | Not sure it carries over. That region had a fast network. *(unreadable)* | 2 | 3 |
| 4 | What the completion results show | ask_again (critique) | 1: the last question needs another try | Sorry, I did not follow that. Could you put it another way? | It only tells us about that one region. If the network is slower elsewhere, timeouts could rise and the gap could change. *(answer)* | 3 | 3 |
| 5 | What the completion results show | ask (justify) | 3: this topic has another type of question | Why do you read this gap as a real difference between the workflows? | I'd rather skip that one. *(skip)* | 4 | 3 |
| 6 | What the completion results show | ask (explain) | 3: this topic has another type of question | What makes the two completion rates comparable? | Both are out of the same 100 tasks. *(answer)* | 5 | 3 |
| 7 | What the completion results show | probe (explain) | 2: something was missing from the last answer | What else can you say about how the two rates compare? | I'd have to look at the table again. *(answer)* | 6 | 4 |
| 8 | What the timeout results show | ask (critique) | 4: open the next guaranteed topic | When might fewer timeouts not mean a better workflow? | I didn't work on the timeout part in the end. *(not my part)* | 6 | – |

## 4. The report

The same text as [expected_report.md](expected_report.md).

## 5. The same paper without an interview

> # Interview record: Noor
> 
> Manuscript: Comparing two workflows on 100 tasks. Identity was not verified. The knowledge graph behind the questions was not reviewed by a person.
> 
> Awaiting interview. There are no answers yet, so there is nothing to report.
