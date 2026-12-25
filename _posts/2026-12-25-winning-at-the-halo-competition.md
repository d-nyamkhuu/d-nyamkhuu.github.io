---
layout: post
title: "Winning at the Halo Competition"
date: 2026-12-25
author: Nyamkhuu Demberelsuren
permalink: /posts/winning-at-the-halo-competition.html
description: "Lessons from the Halo Competition: why GPU optimizations change sign between GPUs, how well speedups can be predicted, and how a correct model failed a correctness check."
---

In December 2026 I spent two weeks trying to make LLM training faster. The [Halo Competition](https://whitecircle.com/halo/competition), run by White Circle, asked participants to take [Halo](https://github.com/whitecircle/halo), an open-source post-training framework, and make it train a given model faster without changing what the model learns.

I submitted three entries to its optimization tracks. Two of them won their track, and the third came second. These are the numbers from the [official results page](https://whitecircle.com/halo/competition/submissions):

| Model | Base | Optimized | Speedup | Place in its optimization track |
|---|---:|---:|---:|---|
| Nemotron 3.5 Lightning | 3.41 | 19.1 | 5.6× | 1st |
| Inkling-2-Mini | 3.29K | 17.4K | 5.3× | 2nd |
| GPT-OSS-20B | 16.1 | 23.7 | 1.47× | 1st |

*Training throughput per GPU, on NVIDIA B200 GPUs. The GPT-OSS row is in samples per second. Throughput can't be compared between rows, because the benchmarks differ.*

I also had a fourth entry, for Gemma 4, and withdrew it a few hours before the deadline. This post covers that story too.

**Contents**

* TOC
{:toc}

## The competition

The competition had two kinds of tracks: *post-training*, where you train a model to do something useful, and *optimization*, where you make Halo itself faster. I only entered optimization, because post-training results are subjective and hard to measure objectively.

Each optimization track was tied to one model, and you chose what to work on within it: data processing, tokenization, supervised fine-tuning (SFT) step time, reinforcement learning (RL) throughput or weight loading. The organizers provided reference workloads for each model, so you could pick one of them and optimize it.

It was scheduled for December 1–10. A few days in, the deadline moved to December 13, 11:59 PM Pacific. By the end there were [1,540 submissions from 694 teams](https://whitecircle.com/halo/competition/submissions).

### Choosing the tracks

There were seven optimization tracks, one per partner. I worked on four: Nemotron, Inkling, GPT-OSS and Gemma. Which ones to skip was a decision about competition as much as about models.

- **Meta (Muse).** There had recently been a competition for Meta's models about optimizing *kernels*, the functions that run on a GPU. I expected other participants to reuse those kernels, which would make it hard to stand out.
- **Hugging Face.** Here you could pick almost any small open model, and that was the problem. Someone could find a model with an easy bottleneck and get a large gain from a few changes, while the model I had picked might need far more work for the same gain.
- **Mistral.** Their models seemed less commonly used in the community. My time and GPU budget were limited, so I had to skip something.

### How entries were scored

An optimization entry could earn up to 100 points:

| Criterion | Points |
|---|---:|
| Decrease in end-to-end training time | 35 |
| Uniqueness: first to suggest, implement and measure the method | 20 |
| Single step time | 15 |
| Lines of code and modularity | 15 |
| Writeup | 15 |

The first row is relative to the best entry in the track. In the organizers' words on Discord, points = 35 × (gain − 1) / (best gain in the track − 1). If the best entry is 1.5× faster and yours is 1.25× faster, you get half the points.

End-to-end time means preparing about 90 million tokens and training on them once. This makes some optimizations worth much less than they look. In the organizers' example, data preparation takes 30 seconds and training takes 90 minutes. Making preparation twice as fast saves 15 seconds, while making each step twice as fast saves 45 minutes. They explained this on December 7. By then I had already spent time on making data preparation many times faster.

### The constraints

These rules shaped the engineering the most:

- **The model must learn the same thing.** Every benchmark runs two versions: the original Halo, which I call the *base*, and the version you submit. It checks that both see identical batches, and that the first-step loss of your version stays within a narrow band around the base's.
- **Every benchmark size counts.** For SFT, the gain is the geometric mean over sequence lengths from 1k to 32k, each at batch 1 and at the largest batch that fits. A slowdown at any size lowers the result, so you can't tune for one size and ignore the rest.
- **Only what the base can run counts.** If your version fits a batch that the base can't, you earn nothing for it. Memory savings are useful only when they buy speed.
- **Only data center and workstation GPUs count.** Halo needs NVIDIA Hopper (H100, H200) or Blackwell (B200, B300, RTX PRO 6000).
- **Code size is scored.** I dropped changes that worked because they weren't worth their lines. One gave 1–1.7% for 399 lines. The clearest case was data preparation, which includes tokenization (turning text into numbers). My first version was a custom engine with 3,257 lines of C and 1,344 lines of Python around it. It was 18 times faster than the base on average. I replaced it with 188 lines of Python that call a fast tokenizer library already included in Halo. That version is 7.6 times faster. It still saves 92% of the time that the C engine saved, because once a 28-second job takes 4 seconds, there isn't much left to win.
- **Reused work counts for less.** Plugging in an existing kernel library earns less than writing something new.

## Working with coding agents

Coding agents wrote most of the code. I chose the direction, set the budget, and decided what to keep and what to ship. When I say "I" in this post, that often means work I directed and agents carried out. I couldn't have covered this many models, GPU types and custom kernels in two weeks alone.

By the end, the setup looked like this (Figure 1):

- A **coordinator** (Claude Opus 5.5) wrote briefs, kept track of work and handled merges.
- **Builders** (Gemini 4 Neon) each implemented one optimization on its own branch.
- One **GPU runner** (GPT-6.3 Astra) owned the GPU queue, so that two jobs never competed for the same machine.
- **Reviewers** (Claude Opus 5.5), using a different model from the builders, checked every branch.
- An **analyst** (Gemini 4 Neon) read every *profile*, a recording of what the GPU did during a run, and argued about what to try next.

![Coordinator briefs builders, the GPU runner times each branch, a reviewer approves it, asks for fixes or sets it aside, and an analyst suggests next ideas](../assets/winning-at-the-halo-competition/agents.svg)

*Figure 1. How a change moved through the agents in the last round. Three builders worked in parallel, each on its own area. Every agent also reported back to the coordinator.*

Three things made the biggest difference.

**Independent review.** By my count, about 19 of 41 first reviews held back a merge, asking for fixes, more evidence or a smaller change. In one case, a change had been tested in a memory-saving mode that Halo doesn't use for these models. According to the reviewer's analysis, in the real mode it would have kept about 5.7 GiB per layer that was never freed.

**Someone whose job is to disagree.** At one point the agent running the GPUs reported that no large improvements were left. The profiles showed the GPU idle for 34–47% of the time. I added the analyst, gave it access to the live results and let it challenge decisions to give up on an idea. The Inkling work that followed cut another 5.4% off the time of a training step at one of the larger benchmark sizes.

**A limit on persistence.** Agents don't get bored, so they'll keep working on an idea long after it has stopped making sense. An idea was set aside after about 2.5 hours or 8 GPU jobs without a gain.

There were failures too. Finished agents forgot to report back. One agent's leftover files filled the memory of my small development machine and killed the next agent. When I asked a question like "do we need this?", the coordinator took it as an instruction and changed the plan. Each of these turned into a written rule, and by the end the rules file was one of the most useful things in the repository.

## Looking for ideas in other projects

Coding agents helped me a lot, but every other participant could use them too. Anyone can ask Gemini 4 Neon to make a training step faster, and it would probably suggest similar things to all of us. To be competitive, I needed ideas from somewhere else.

Many teams work on the same problems, and most of their work is public. I set up a search through recent pull requests from 25 open-source projects, including vLLM, SGLang, Megatron-LM, TRL, Triton and QuACK (a library of GPU kernels that comes up often in this post). In three months, they had received more than 54,000.

Three agents from different model families did the search independently: GPT-6.2 Astra, Claude Opus 5.5 and Gemini 4 Neon. Figure 2 shows how the list of one of them shrank.

![From 54,403 pull requests to 234 useful ones for one agent, and from 77 combined ideas to a top 30](../assets/winning-at-the-halo-competition/funnel.svg)

*Figure 2. How 54,403 pull requests became a short list. The upper part shows the numbers of one of the three agents (Claude Opus 5.5).*

The filtering went from cheap to expensive:

1. **Keywords.** Drop documentation, tests, other hardware, and models I wasn't training.
2. **Titles.** A small, cheap model read the remaining titles and kept anything that might matter.
3. **Full read.** Agents read the description and the changed files, and checked whether Halo already did the same thing.
4. **Score.** For each idea, estimate the gain on *our* workloads, using the time shares from our own profiles. A pull request that makes something 10 times faster is worth nothing if we spend 0.1% of the step there.
5. **Combine.** Only after all three had finished did I merge their lists. That gave 77 different ideas, and I kept a top 30.

I ranked ideas by how many agents had picked them before looking at the predicted gain. One agent's estimates were typically 3.8 times higher than the others', so sorting by gain alone would have filled the list with its favorites.

Then each idea was built on its own branch and measured again on our models. Here is what happened to a few of them (the percentages are gains in training speed):

| Source | Idea | Result |
|---|---|---|
| [Megatron-LM #9855](https://github.com/NVIDIA/Megatron-LM/pull/9855), [vLLM #69207](https://github.com/vllm-project/vllm/pull/69207) | Process the data of Mamba layers, which Nemotron uses, in an order that suits the GPU's cache | Part of a kernel bundle that gave 3.1–4.2% |
| [transformers #51355](https://github.com/huggingface/transformers/pull/51355) | To save memory, some values are thrown away and computed again later. Delay that until they're needed | 9.1%, together with two other changes |
| QuACK 0.6.4 | A newer version of its kernel for multiplying many matrices at once | 1.4–6.3%, after I fixed a crash |
| [QuACK #200](https://github.com/Dao-AILab/quack/pull/200) | A new way to divide the work among GPU cores | Dropped: slower on all 32 input sizes I tested |

On December 12, one agent did a second, 20-minute round over 27 projects, looking only at the newest pull requests. It sent 12 more ideas straight to the agents that were writing code.

## Compute and credits

The competition gave me $450 in GPU credits: $200 for Modal, $150 for Hugging Face and $100 for NVIDIA Brev. Some partner credits were narrower than they sounded. The Nebius ones, for example, covered its model API, not GPU rental.

I also had a Gemini Ultra subscription. It came with a lot of compute units for Google Colab, where I could use an RTX PRO 6000, and with some Google Cloud credit. So the RTX PRO 6000 was the GPU I could use most freely.

In total I spread the work over six providers:

| Provider | What I ran there | GPU hours | Competition credits | Spend (estimate) |
|---|---|---:|---:|---:|
| Modal | B300, B200, and 1–4× H200 | 22 | $200 | $207 |
| Hugging Face Jobs | 1× and 2× H200, early validation | 24 | $150 | $129 |
| NVIDIA Brev | 1× H200, 2× H100 | 19 | $100 | $86 |
| Nebius | 1× and 8× B200, including all final runs | 42 | none for GPUs | $176 |
| Google Cloud | RTX PRO 6000, H100, and CPU machines for tests | 14 | none (Gemini Ultra credit) | see below |
| Google Colab | RTX PRO 6000 | 8 | none (Gemini Ultra) | compute units |

*GPU hours are approximate, and spend comes from my own logs, not from invoices.*

I used most of the credits, about $415 of the $450, and they paid for about half of the GPU hours. The final runs on eight B200s weren't covered by them.

To put $450 in perspective, Modal charges $7.49 per hour for one B200, before CPU and memory. At that price, the credits buy about 60 hours of a single B200, or seven and a half hours of the eight-GPU machine that the final runs needed.

Adding up the GPU hours column gives about 130 hours across all providers. That sounds like a lot until you divide it by four models, five GPU types and two weeks. On the last day, eight B200s cost $28 per hour, while a single RTX PRO 6000 cost $2.23. So much of the project was about learning as much as possible without touching the expensive machines.

### How to test cheaply

**Start with the cheapest GPU that can answer the question.** I settled on this order: RTX PRO 6000, then H100 or H200, then B200 or B300 only to confirm. Figure 3 shows why. I didn't start there. A week in, I found an agent debugging a script on a B300, the most expensive single GPU I was renting.

![Price per hour of each test machine, from $2.23 for an RTX PRO 6000 to $28 for eight B200s](../assets/winning-at-the-halo-competition/ladder.svg)

*Figure 3. What each step of testing cost per hour. These are prices I paid or was quoted during the competition, and spot prices changed daily.*

**Use small models with real shapes.** A *mini model* here is a model with the real architecture and layer widths but only 6–10 layers. With random weights there is nothing to download, and it still runs the real kernels. My first overnight run tested three of them for about $2.40 in total.

The next step up is a *cut-down real model*, with real weights but some layers and experts removed. It shows how big a gain is on realistic data. Only changes that passed both cheap steps went on to the full model (Figure 4).

![Three testing steps: mini model, cut-down real model, full model on eight B200s](../assets/winning-at-the-halo-competition/proxy.svg)

*Figure 4. The three testing steps. Most questions were answered on the left, where mistakes are cheap.*

**Split one GPU to test multi-GPU code.** Large *mixture-of-experts* (MoE) models route each token to a few small networks, called *experts*. With *expert parallelism*, the experts are spread over several GPUs, and tokens travel to the GPU that holds their expert and back. Testing that normally needs at least two GPUs.

NVIDIA has a feature called *MIG* (Multi-Instance GPU) that splits one physical GPU into up to seven smaller ones. Each instance gets its own cores, its own part of the L2 cache and its own memory, and programs see it as a separate GPU. It's often used to share one card between several users. I used it to turn one B200 into two GPUs, each with 70 cores and 89 GiB of memory (Figure 5), and ran one process on each.

![One B200 split by MIG into two instances with 70 cores and 89 GiB each, good for checking correctness but not speed](../assets/winning-at-the-halo-competition/mig.svg)

*Figure 5. Splitting one B200 with MIG. The hardware keeps the two halves apart, so each process behaves as if it had its own GPU. NVIDIA's [MIG guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/concepts.html) has diagrams of all the possible splits.*

This was enough to check that training gave the same losses as before. The halves exchange tokens at only 42.5 GB/s, far slower than two real GPUs connected by NVLink. So MIG can tell you whether multi-GPU code is correct, but not whether it's fast.

**Rent machines that can disappear.** Spot instances are cheap because the provider can take them back at any time. On one bad night, single B200s lasted 10–20 minutes each. This is workable if every job can resume, results are copied off the machine continuously, and a script restarts the same machine from the same disk.

### The $102 snapshot

My most expensive mistake involved no GPU at all. Setting up a machine took time, so I saved a fully prepared 141 GiB disk as a snapshot on Google Cloud and started new machines from it.

Restoring a snapshot is billed per GiB, and it costs more across continents. My snapshot was in Europe. When European capacity ran out, a fallback loop tried eight US zones in a row. Each attempt restored the snapshot, was billed for it, and then failed because that zone had no GPUs either. That loop cost $57 and never started a machine. Together with about 16 normal restores, the snapshot cost $102. The machines themselves cost about $10 over the same days.

My cost tracking missed it completely, because it multiplied hours by hourly compute price. If you build a budget guard, compare it with the provider's billing page from time to time.

## Where a training step goes

Before looking at GPUs, it helps to know what we're optimizing. The time of a training step splits into three parts:

- **Computing**: the GPU is running kernels.
- **Waiting for other GPUs**: tokens or gradients are in transit and nothing else can proceed.
- **Idle**: the GPU has nothing to do, usually because the CPU hasn't told it what to run next.

It's natural to look for speedups in the first part. For two of the three models I submitted, the biggest problem was in the third.

### Nemotron: do the work once instead of eight times

The Nemotron benchmark uses *offline GRPO*, an RL method in which the model scores several pre-written answers to the same prompt and learns from how they compare. Figure 6 shows one training step before and after my changes.

![Nemotron step: base 3,546 ms with 23% busy, optimized 511 ms with 48.5% busy](../assets/winning-at-the-halo-competition/nemotron.svg)

*Figure 6. One Nemotron training step on one of the 8 GPUs. Idle time fell by 90%. Profiling slows both versions down: without it, the steps take 2.34 and 0.42 seconds.*

In the base code, the GPU was busy for only 23% of the step. The code scored the 8 answers one at a time, in 8 separate passes. Each pass through an expert layer exchanges tokens between all 8 GPUs, so the model paid for that exchange 8 times.

The largest single change was to join the 8 answers into one long sequence, with markers so that they can't see each other, and run it once. This is called *packing* (Figure 7). It also removes the padding tokens that make all answers equally long. On a 14-layer version of the model with 2 H200s, packing alone made training 1.76 times faster. Custom kernels for the Mamba layers and the log-probability computation, and less recomputation in the backward pass, did much of the rest. The number of kernels launched per step fell from 84,274 to 4,463.

![Eight padded passes with eight exchanges, against one packed pass with one exchange](../assets/winning-at-the-halo-competition/packing.svg)

*Figure 7. Packing. The base pads each answer to the same length and runs it separately, with its own token exchange in every expert layer. Packing runs all 8 as one sequence. Lengths are illustrative.*

### Inkling: launch fewer, larger kernels

Inkling-2-Mini runs its layers in a loop, for 48 layer passes per forward. The base code ran each pass as many tiny operations. I write benchmark sizes as *sequence length × batch size*, so 1k×1 is one sequence of 1,024 tokens per GPU. At that size, the base needed 39,982 kernel launches per step, and the GPU sat idle 69% of the time waiting for the next one.

I replaced the smallest operations with fewer, larger kernels. For small batches, I recorded the whole training step once as a *CUDA graph*, which the GPU can replay with a single call instead of being told about every kernel. Figure 8 shows that the gains were largest at the smallest sizes, where launch overhead dominates.

![Inkling speedup at nine sizes, from 8.4× at 1k×1 to 4.6× at 8k×3](../assets/winning-at-the-halo-competition/inkling.svg)

*Figure 8. Inkling-2-Mini speedup over the base on one B200, at each of the 9 benchmark sizes (sequence length × batch size) that the base can run.*

### GPT-OSS: a base that was already good

GPT-OSS had no such easy win. Its base code already launched only 5,595 kernels per step, and half of the step went to waiting for other GPUs. Experts are also used unevenly: some received over three times the average number of tokens, and everyone waited for the busiest one. Packing, merging expert kernels, splitting work by token rather than by expert, and moving communication into the background gave 1.465×. Figure 9 shows that the waiting shrank, but part of it turned into idle time, which is the next thing to fix.

![GPT-OSS step: base 202 ms computing, 227 waiting, 27 idle; optimized 92, 127 and 129](../assets/winning-at-the-halo-competition/gptoss.svg)

*Figure 9. One GPT-OSS training step on one of the 8 GPUs, from a profile. The 1.465× result comes from separate runs without the profiler.*

## How I profiled the runs

The numbers in the previous section come from *profiling*, which means recording what the GPU does while the program runs. NVIDIA has two tools for this, and it took me a while to understand when to use which.

**[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) (`nsys`) shows the whole step as a timeline.** You see when the CPU launches each kernel, when the GPU runs it, when GPUs exchange data, and the gaps where nothing happens (Figure 10). It answers the question "where does the time go?".

![Sketch of an nsys timeline with CPU launches, GPU kernels, a token exchange and idle gaps](../assets/winning-at-the-halo-competition/nsys.svg)

*Figure 10. What an nsys recording lets you see. This is a simplified sketch. A real recording has thousands of kernels per step.*

**[Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) (`ncu`) looks inside a single kernel.** It reads counters built into the GPU hardware: how busy the matrix units are, how much memory bandwidth is used, how often data was found in the cache. It answers the question "why is this kernel slow?".

You need both, because a busy GPU isn't always a productive one. On Inkling at 4k×7, `nsys` showed the GPU busy for over 99% of the step. That looks perfect, but it only means that some kernel was always running. `ncu` showed a different picture (Figure 11).

![ncu counters: the matrix multiplication uses 93% of the matrix units, the attention kernel 23%, with 256 MB of spilled registers](../assets/winning-at-the-halo-competition/ncu.svg)

*Figure 11. Two kernels from the same Inkling training step on a B200, measured with ncu at 4k×1. Both keep the GPU "busy", but only one of them uses it well.*

The matrix multiplication was close to the limit of the hardware, so there was nothing left to gain there. The attention kernel used only 23% of the matrix units, and the counters explained why. It needed more *registers*, the small storage slots that each thread works with, than the GPU could give it. The rest *spilled* into much slower memory, 256 MB of it on every launch, and the kernel launches 48 times per step. Its threads also kept colliding when they accessed the same part of on-chip memory.

I rewrote the attention kernels so that they don't spill. On an H200, attention became 1.2 times faster at 4k×1 and 1.35 times faster at 16k×1. At 1k×1 it got about 12% slower, which mattered less because attention is only about 5% of the step there.

### Your own machine or someone else's container

`nsys` timelines worked almost everywhere. `ncu` didn't. On Hugging Face Jobs, my code ran in a container on a machine I didn't control, and `ncu` stopped with an error called `ERR_NVGPUCTRPERM`. Hardware counters can leak information about other programs on the same GPU, so [NVIDIA lets administrators restrict them](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters), and the permission has to come from the host machine.

On a virtual machine (VM) that you rent, you're the administrator and can turn them on. My `ncu` runs on a Nebius VM also used a container, but I could start it with the extra permission (`--cap-add=SYS_ADMIN`). So what matters is who controls the machine.

| | `nsys` | `ncu` |
|---|---|---|
| Question | Where does the time go? | Why is this kernel slow? |
| Shows | Timeline of the CPU, kernels and communication | Hardware counters for one kernel |
| Managed container | Timeline works | Blocked for me |
| Own VM | Timeline, plus GPU utilization over time | Works |
| Effect on speed | Slows the step down somewhat | Runs kernels one at a time and repeats them |

*The utilization graphs in nsys (`--gpu-metrics-devices`) need the same kind of elevated permission as ncu.*

My routine was to run `nsys` first, pick the 8–10 most expensive kernels, and run `ncu` only on those. Both happened in short separate runs, after the first few steps, and never in the runs I used for timing. A few hours with a single B200 VM were enough to profile all four models, for about $9.

## How the speedups were built up

The final numbers hide how many small steps, and how many failures, went into them. Figure 12 shows every change I tried on Nemotron and Inkling.

![Every change tried on Nemotron and Inkling by date, with its measured gain and whether it was kept](../assets/winning-at-the-halo-competition/history.svg)

*Figure 12. Every change by date, with the gain measured for it, on a log scale. Dots are changes I kept, and crosses are changes I dropped. The bottom row holds changes with no training-speed number of their own, for example because they were tested in a bundle or only as a single kernel. Three changes for the larger Inkling-2-Small are left out.*

Three things stand out:

- **A few changes did most of the work.** For Nemotron these were the Mamba kernels, packing, and cutting launches and recomputation. For Inkling, recording the step as a CUDA graph doubled the speed at 1k×1.
- **The rest was a long series of small gains.** Inkling was at 3.03× after the first full benchmark on December 7. Going from there to 5.29× took CUDA graphs and about ten smaller changes worth roughly 1–9% each.
- **About a third of the changes were dropped.** Some were slower, some made no difference, and some helped too little to justify their code.

You can't multiply these percentages to get the final result. They were measured on different GPUs and at different sizes, mostly on models cut down to a few layers.

## One optimization, five GPUs

I could only afford to test on a few GPUs, and the organizers could rerun an entry on others. So I treated each test GPU as a stand-in for its family: an H100 for Hopper, an RTX PRO 6000 for workstation Blackwell and a B300 for data center Blackwell. You might expect the same optimization to help a bit more on one and a bit less on another. Several of mine changed sign instead. Unless I say otherwise, the results in this section come from models cut down to a few layers.

These are the differences that turned out to matter:

| | H100 | H200 | B200 | B300 | RTX PRO 6000 |
|---|---:|---:|---:|---:|---:|
| Memory | 80 GB | 141 GB | 180 GB | 288 GB | 96 GB |
| Memory bandwidth (TB/s) | 3.35 | 4.8 | 8.0 | 7.7 | 1.6 |
| Matrix math, bf16 (TFLOP/s) | 990 | 990 | 2,250 | 2,250 | 500 |
| Cores (SMs) | 132 | 132 | 148 | 148 | 188 |
| L2 cache (MiB) | 50 | 50–60 | 126 | 126 | 128 |
| On-chip memory per block (KiB) | 227 | 227 | 227 | 227 | 99 |

*Approximate datasheet values for the GPUs I tested on. My sources disagree on the H200's L2 cache.*

The RTX PRO 6000 is the odd one out. It has the most cores and a large cache, but a fifth of the B200's memory bandwidth and less than half the on-chip memory per block. A kernel tuned for an H100 may not even fit: the unmodified Halo base crashed on it for two of my four models, because the code assumed that all Blackwell GPUs were data center ones.

### A faster kernel that lost, then won

MoE models spend much of their time multiplying many matrices of different sizes, one per expert. PyTorch has a function for this, and [QuACK](https://github.com/Dao-AILab/quack) offers an alternative. Figure 13 shows what happened when I switched from one to the other.

![Change in training speed from switching to QuACK, from −8.7% to +10.4%](../assets/winning-at-the-halo-competition/quack.svg)

*Figure 13. Change in training speed after switching expert multiplications from PyTorch to QuACK. All bars are full training steps on cut-down models. Blue is faster, orange is slower. The +3.2% result comes from two noisy runs.*

On two H200s, the switch gave +5.3% for Gemma at 4k×1. If I had stopped there, I'd have turned it on everywhere. At 16k×4 it made GPT-OSS 8.7% slower.

A profile showed why. QuACK was dividing the work into tiles and assigning each core its tiles in advance. With uneven experts, a few cores got much more work than others, and the slowest multiplication went from 24 ms to 61 ms. Because the GPUs exchange tokens after each expert layer, one slow GPU then held up the other. Figure 14 illustrates the problem and the fix described below.

![With fixed scheduling one core finishes late while others wait; dynamic scheduling evens out the work](../assets/winning-at-the-halo-competition/schedule.svg)

*Figure 14. Why uneven work hurts fixed scheduling. Both sides run the same 12 tiles on 4 cores. This is an illustration, not measured data.*

My first conclusion was that the library didn't suit multi-GPU Hopper, and I was ready to turn it off there. Then I asked whether the problem was really in the architecture or in our implementation. It was ours. QuACK already had a *dynamic scheduler*, where cores that finish early take the next tile, and Halo's call had it switched off. With it on, the same benchmark went from −8.7% to +3.2%. That was only two runs, with one of them noisy, but it held up in a more careful test on four H200s, at +5.9%.

These H200 tests used GPT-OSS and Gemma models cut down to a few layers. On a B300, the story was different. At 4k×1, QuACK's kernels took 8% less GPU time, and yet the training step was 5% slower. Each call went through Python and took over 50 microseconds to launch, against 12–16 for PyTorch's C++ path. On a fast GPU with little work per call, the GPU finished early and waited. After I shortened the launch path and moved to 16k×10, where each call has much more to do, the result was +10.4%.

> **Tip**: Before concluding that a library is slow on your hardware, compare your call with everything the library supports. The option you need may already exist and be turned off.

### Trading compute for memory traffic

Inkling-2-Small stores its frozen experts in 4 bits. The usual approach expands them to 16 bits in memory and then multiplies. I wrote a kernel that expands them on the fly inside the multiplication, which cuts memory traffic per layer from 8.9 GB to 1.5 GB. The catch is that it couldn't use the fastest matrix instructions.

- On the **RTX PRO 6000**, whose memory is slow, it made the 4k×1 training step 52–55% faster.
- On the **H100**, the same kernel ran at 0.6 times the speed of the original. The H100 has more bandwidth, so there was less to save, and it lacks the hardware instruction for unpacking 4-bit numbers.
- On the **B300**, it won when each expert had few tokens and lost when it had many. The crossover was around 48 tokens per expert.

All three results follow from the hardware. The kernel trades compute for bandwidth, which pays off only where bandwidth is the scarce resource. It isn't in my final entries, which don't include Inkling-2-Small.

### Cache size decides

A GPU keeps data in several places, and it helps to think of a kitchen. On-chip memory is the cutting board: tiny, but right in front of you. The *L2 cache* is the counter, which holds more and is still close. The GPU's main memory is the storeroom, which holds everything, but every trip takes time.

A kernel is fastest when the data it needs next is already on the counter. So a common trick is to split a big job into *tiles*. You finish one tile completely before starting the next, and choose the tile size so that everything it needs fits in the L2 cache (Figure 15).

![Three levels of GPU memory, and attention tiles that fit the 128 MiB cache of an RTX PRO 6000 but must be much smaller on an H200](../assets/winning-at-the-halo-competition/cache.svg)

*Figure 15. Top: the three main places for data on a GPU (not to scale). Bottom: the same attention code on two GPUs. The light blue areas show the L2 cache sizes to scale, and the tiles inside are illustrative.*

Gemma 4 has a few attention layers with unusually wide heads, which produce a lot of intermediate data. On the RTX PRO 6000 I wrote a version whose backward pass works on tiles that fit in the 128 MiB L2 cache. On a 6-layer model it made training 3.6% faster at 16k×1 and 7.3% faster at 32k×1.

On an H200, the same backward pass was 3.4–4 times *slower*. Its cache is less than half the size, so the tiles had to shrink. At 16k tokens this meant about 4,700 separate launches, each too small to use the GPU well. I kept the kernel for workstation Blackwell only.

### An optimization that lost everywhere

One change looked fine only because of how I had measured it. It computed the gradient norm piece by piece during the backward pass, and I had tested it bundled with other changes that were faster. Tested alone, it was slower on every GPU, as Figure 16 shows.

![128 blocks can use 1.3 TB/s of each GPU&#x27;s 1.6, 3.35 or 7.7 TB/s](../assets/winning-at-the-halo-competition/gradnorm.svg)

*Figure 16. Share of each GPU's memory bandwidth that the gradient norm kernel could use at most (blue), and the measured change in training speed.*

The better the memory, the bigger the loss. The kernel always launched 128 blocks, whatever the GPU, and 128 blocks can only request about 1.3 TB/s of data. That hardly matters on a card with 1.6 TB/s. On a B300, it leaves most of the bandwidth unused.

### What I do now

- **Decide on hardware properties, not names.** Halo treated "Blackwell" as one thing, and it is at least two. My code checks the exact compute capability, and measured properties such as cache size, core count and free memory.
- **Write one variant per family where tuning matters**, with a portable fallback and a switch to turn it off.
- **Never choose a default from one size.** Check short sequences at batch 1 and long sequences at the largest batch. Results flipped between the two on both Hopper and Blackwell.
- **Retest what you rejected.** I rechecked six ideas that I had dropped on the RTX PRO 6000. Three of them won on an H200 or B300.

I should be clear about what this doesn't show. All my final numbers are from B200s. I tested the paths for the other GPUs during development, and I didn't rerun the final code on them.

## Predicting speedups without running them

GPU time was limited, and some experiments had disappointing results that looked obvious afterwards. Could they have been predicted? On December 6, I had two agents independently go through 36–38 of our past experiments and ask what information would have predicted each result. That became a playbook, which every later experiment had to consult before booking a GPU.

### The method

Most useful predictions came from three small calculations.

**1. How much of the step does the change touch?** Say a step takes 100 ms, and you want to improve a part that takes 25 ms. If you make that part 20% shorter, you save 5 ms. Even if you made it free, you'd save only 25 ms (Figure 17). The rest of the step doesn't care about your change.

![A 100 ms step with a 25 ms part: 20% off that part gives 95 ms, removing it gives 75 ms](../assets/winning-at-the-halo-competition/amdahl.svg)

*Figure 17. A change can only speed up the part it touches. Numbers are in milliseconds.*

This is known as Amdahl's law. If `f` is the share of the step you touch (0.25 here) and `r` is how much of it you remove (0.20 here), then:

```
speedup = 1 / (1 − f × r) − 1
```

One trap is what to count in `f`. If the GPU computes while tokens are in transit, making the transfer faster saves nothing, because nobody was waiting for it. Only count time when the rest of the step is really waiting.

**2. How much work does each launch get?** Launching a kernel costs about the same whether it processes ten tokens or ten thousand. If there's little work per launch, you mostly pay for launching (Figure 18). In an MoE model, the tokens are divided among the experts, so each expert may get surprisingly few:

```
tokens per expert = GPUs × tokens per GPU × experts per token / total experts
```

GPT-OSS has 32 experts and sends each token to 4 of them. On one GPU at 4k×1, that's 4,096 × 4 / 32 = 512 tokens per expert. At 16k×10, it's 20,480.

![With 512 tokens per expert the launch dominates, with 20,480 the work does](../assets/winning-at-the-halo-competition/tokens.svg)

*Figure 18. The same kernel with little and with a lot of work. The blue bars are to scale with each other. The launch cost is illustrative.*

This one number explained most of the sign flips in the previous section. With few tokens per expert, a kernel that is quick to launch wins. With many, the kernel with the best throughput and the most even split of work wins.

**3. What runs out first?** A kernel needs several things at once: calculations, data from memory, and enough *blocks* (groups of threads) to ask for that data. Whichever runs out first sets the speed. It's like a restaurant with too few waiters, where a faster kitchen doesn't get the food out any sooner.

The gradient norm kernel above is an example. Its 128 blocks can each request 4 KB at a time, and each request takes about 400 ns to come back. That gives 128 × 4 KB / 400 ns = 1.3 TB/s, whatever the GPU. Figure 19 shows what this means for reading 10 GB. On the RTX PRO 6000, the blocks aren't much slower than the memory. On the B300, the memory could deliver the data six times faster, but the blocks can't ask for it quickly enough.

![Reading 10 GB: 128 blocks need 7.7 ms on both GPUs, while memory could deliver it in 6.3 ms or 1.3 ms](../assets/winning-at-the-halo-competition/limits.svg)

*Figure 19. Time to read 10 GB under each limit, calculated from the bandwidth of each GPU. The kernel takes at least as long as the longer bar.*

### A worked example

After fixing QuACK's scheduling on two H200s, I wanted to know if the gain would hold with four. The benchmark was an 8-layer GPT-OSS at 16k×4. It has 32 experts and sends each token to 4 of them.

Each GPU holds 4 × 16,384 = 65,536 tokens, so each expert gets 4 × 65,536 × 4 / 32 = 32,768 tokens. That is far above the 2,048 where the dynamic scheduler starts to pay off, so all of these calls should use it.

From the two-GPU profile, the expert multiplications took 22–28% of the step as exposed time, and I expected the scheduler to remove 17–22% of that:

```
low:   1 / (1 − 0.22 × 0.17) − 1 = 3.9%
high:  1 / (1 − 0.28 × 0.22) − 1 = 6.6%
```

The prediction, written down before the GPUs were booked, was 3.8–6.5%, with 5.2% as the central value. The measurement was 5.9%.

This looks impressive, but notice where the inputs came from. I had already measured the same change on two GPUs. The calculation extended a known result to a new setup, and that is much easier than predicting something from scratch.

### How good were the predictions?

To find out, I set up a blind test. I took 46 past experiments and wrote a short description of each one, with the setup but without the result. An agent that had never seen the results had to predict them using only the playbook.

I split the 46 into two groups. The first 28 were for practice: I looked at what the agent got wrong and improved the playbook. The other 18 stayed hidden, and I used them only for scoring. If the playbook taught something general, the score on the hidden group should rise too.

Hiding the answers was harder than it sounds. A separate agent looked for leaks before every round, and the first pass raised 55 flags. Some descriptions mentioned measured values such as "fast ~70 ms steps", and others included commit hashes that could be looked up.

Over five rounds, on the 18 hidden experiments:

| | Correct (of 18) |
|---|---:|
| Direction: gain, loss, or within 3% | 13–17 |
| Direction and size | 6–8 |

*"Size" means within 3 percentage points or 35% of the measured value, whichever is larger. Each round is a single run on a small sample.*

Predicting the direction worked. Predicting the size didn't, and five rounds of improving the playbook didn't change that. The score on the 28 practice experiments rose from 43% to 64%, while the score on the hidden ones went nowhere (Figure 20). If I hadn't kept a hidden group, I'd be reporting a big improvement here.

![Over five rounds, scores rose from 43% to 64% on practice experiments and stayed at 33 to 44% on hidden ones](../assets/winning-at-the-halo-competition/blind.svg)

*Figure 20. Share of correct predictions over five rounds. Each round is a single run.*

I also tried it on 15 hidden pull requests from public repositories. There, the agent got the direction right for 10–11, and always answering "it's a gain" would have scored 14. People don't publish pull requests that make things slower.

### Where predictions failed

| Change | Predicted | Measured |
|---|---|---|
| QuACK dynamic scheduling, 4× H200 | +5.2% | +5.9% |
| Same change, 2× H200 | +3.5% | +5.5% |
| Dynamic vs. static scheduling, 1× H200 | +0.4% | +4.6% |
| Merged GPT-OSS expert kernels, H200 | at most +2.4% | +1.6% |
| Overlapping token exchange with compute, 2× B300 | at most +2–7% | −0.6% to −5.1% |
| QuACK's newer tile scheduler, B300 | +3.3% | slower on all 32 shapes |
| Largest batch for GPT-OSS on an H200 | 4 won't fit | 4 fit, with room to spare |

The token exchange experiment is the miss I learned the most from. With expert parallelism, each GPU holds only some of the experts. Before an expert layer can compute, the tokens have to travel to the right GPU, and in the meantime the GPUs mostly wait. My idea was to cut the tokens into two or four parts. While the second part is still in transit, the GPU can already compute on the first (Figure 21).

![Overlapping the token exchange was expected to finish earlier but finished later](../assets/winning-at-the-halo-competition/overlap.svg)

*Figure 21. Splitting the token exchange in two. I expected the waiting to disappear behind computation. In practice, most of it was waiting for the other GPU, and the extra launches made the step longer. The bars are illustrative.*

From the profile, I estimated that this could save at most 2–7% of the step. It turned out slower at every size where it was active, by 0.6–5.1%. Two things went wrong:

- **Most of the waiting wasn't about transfer.** One GPU had received more tokens than the other and was still computing. Sending tokens in smaller parts doesn't make the slower GPU finish sooner.
- **Every part has a cost.** Two parts need twice as many launches, each with half the work, which is the problem from the second calculation above.

The 2–7% told me how much the change could gain at best. It said nothing about what the change would cost.

So I now use predictions to decide what to build and what to skip, to choose the smallest experiment that could prove me wrong, and to notice when a result is suspicious. I don't use them in place of the measurement.

## When the benchmark lies

Some of the most expensive confusion came from results that were wrong, not from code that was slow.

**A slower build that looked faster.** A Nemotron change cut a 10-step run from 16.8 to 11.7 seconds. The steady step time had gone *up*, from 0.72 to 1.12 seconds. The base had run first and spent about 9.5 seconds compiling an attention kernel, and the second run reused the compiled copy. Total time over a few steps mostly measures who ran first, so I look at per-step times.

**A warm-up that covered one path.** Kernels are compiled the first time they're used, so Halo runs a warm-up before training. When I added the dynamic scheduler, the warm-up used small inputs that never reached the 2,048-token threshold. The new kernels compiled inside the first real step, which took 32 seconds, against 6 without QuACK. With several GPUs this can be worse than slow, because the others wait and can time out. All tests had passed. A code review found it.

**A correctness test that skipped the code.** The *optimizer* is the part of training that updates the model's weights. On every step, it first builds a list of the weights to update. That list is almost always the same, so I changed the code to build it once and reuse it on later steps. It only has to be rebuilt when the set of weights changes.

To check the change, I compared its results with the original code, and they matched exactly. But the test had never reused the list. One of its weights was updated only on every other step, so the set of weights kept changing and the list was rebuilt each time. The original code also rebuilds it each time, so I had only compared the old behavior with itself. In real training, the set stays the same and the list is reused from the second step on (Figure 22).

![My test rebuilt the list on every step, while real training reuses it from step 2](../assets/winning-at-the-halo-competition/cachetest.svg)

*Figure 22. What the changed code did on each step. Reusing the list is the part I had added, and my test never ran it.*

A reviewer caught this. I fixed the test so that the list was reused, and the results still matched. The change had been correct all along, but my first test couldn't have told me.

**A setting that did nothing.** The log said that a CUDA setting for overlapping work had been applied. The profile showed no overlap. An import had already initialized CUDA a few lines earlier, and after that the setting is ignored.

**My own tests slowing down my benchmarks.** On the last night, three unrelated Gemma changes all came out 3–4% slower. One of them shared no code with the others. The cause was a CPU test suite running on the same machine. These benchmarks are partly limited by the CPU, so anything else running there counts.

Tokenization gave it away. It uses no GPU at all, yet it was also 4.5–6.4% slower in the affected runs. Now I compare the tokenization time of the two runs first. If it differs, something else was using the CPU, and I throw both runs away.

Most of these come down to one habit: check which code ran before believing how fast it was. Log the kernel names, the cache hits and the settings in effect after startup, not the ones you asked for.

## The final runs

A final run compares the base and your version in the same job, with the same data and seed, after a discarded warm-up for each. The rules first asked for three repeats, and the organizers later said that one was enough.

I ran one, because that was what I could afford. The machine for the largest runs cost $28 per hour, and three repeats would have roughly tripled the time on it. The downside is that my final numbers have no error bars, and I said so in the submissions.

Three of the four benchmarks needed eight B200s in one machine. I had tried to rent one from Nebius on December 7, as a spot instance. The spot price was $7.92 per hour at first, against about $68 for a machine that can't be taken away. But there was no capacity, and by evening the spot price was around $20. On December 13, the last day, I paid about $28. Inkling needed only one B200 and had already finished that morning. Figure 23 shows the whole day.

![Timeline of December 13: Inkling in the morning on one B200, the other three in the afternoon on eight](../assets/winning-at-the-halo-competition/timeline.svg)

*Figure 23. The final runs on December 13, in UTC. Dashed lines mark the moments when the provider took the eight-GPU machine back. Times are approximate, and the hours between morning and afternoon are cut out.*

The eight-GPU machine was taken away four times in about an hour. A script restarted it each time and the jobs resumed. Nemotron finished between two interruptions, at 5.610×. The whole day cost $102.

| Model | Benchmark | GPUs | Speedup | Peak memory per GPU |
|---|---|---:|---:|---|
| Nemotron 3.5 Lightning | offline GRPO | 8 | 5.610× | 40 → 47 GiB |
| Inkling-2-Mini | LoRA SFT, 9 sizes | 1 | 5.288× | varies by size |
| GPT-OSS-20B | offline GRPO | 8 | 1.465× | 69 → 40 GiB |
| Gemma 4 26B-A4B | offline GRPO | 8 | 1.148× | 51 → 83 GiB |

The small-model tests had pointed in the right direction and been wrong about the size. For Nemotron, a cut-down model on one B200 had suggested 9.8×. It had no communication between GPUs, and that is where much of the remaining time goes.

### Why Gemma failed

The first Gemma run was fast, about 1.6 times the base in warm-up. It also failed the correctness check: its first-step loss was 37% off, and the limit is 1%.

The obvious suspects were a bug or reduced precision. But nothing in the Gemma entry was quantized, and an audit of all 80 changed files found no error. Turning off all 16 optimization switches at once still left the loss 18% off. The gradient norm of that step was also far off. Yet the average log-probabilities matched to within 0.4%, and the second step's loss to within 0.05%.

The explanation was in the loss itself. The GRPO loss adds a positive term from good answers and a negative term from bad ones. For Gemma, on this data, they almost cancelled out. The base's first-step loss was 0.0016, so a 1% limit allowed a difference of 0.000016.

Now compare the three models that ran the same benchmark:

| Model | First-step loss | Allowed difference | Actual difference | Result |
|---|---:|---:|---:|---|
| Nemotron | −0.1207 | 0.00121 | 0.00003 | pass |
| GPT-OSS | 0.0329 | 0.00033 | 0.00033 | pass, at 99.65% of the limit |
| Gemma | 0.0016 | 0.000016 | 0.00059 | fail, at 37 times the limit |

Figure 24 shows the same differences relative to each model's limit.

![Loss difference as a multiple of the allowed difference: Nemotron 0.02, GPT-OSS 0.997, Gemma 37](../assets/winning-at-the-halo-competition/band.svg)

*Figure 24. First-step loss difference divided by the allowed difference, on a log scale.*

GPT-OSS and Gemma moved by similar amounts, and one passed while the other failed. The difference was how close to zero each loss happened to be. Even Nemotron's tiny shift would have failed Gemma's check.

Where does a shift like this come from? Models train in *bf16*, a 16-bit number format that keeps only two to three significant digits. After every operation, the result is rounded to the nearest number the format can store.

That makes the order of operations matter. Take 256 + 1 + 1, as in the top half of Figure 25. In bf16, there is no 257: between 256 and 512, only even numbers exist. If you add from left to right, each 1 is rounded away and you get 256. If you add the two ones first, you get 258. Neither order is a bug.

![Adding the same numbers in a different order gives 256 or 258 in bf16, and a tiny shift can swap which expert is chosen](../assets/winning-at-the-halo-competition/rounding.svg)

*Figure 25. Top: the same sum in two orders, with every result rounded to bf16. Bottom: how a tiny change in scores can send a token to a different expert (illustrative).*

Almost any faster kernel does its operations in a different order, or rounds once where the original rounds three times. The differences are normal and usually harmless. In an MoE model they can grow, because Gemma's *router*, the part that chooses experts for each token, picks the top 8 of 128. If the 8th and 9th are nearly tied, a tiny rounding difference swaps them, and the token takes a different path from there. I should say that this last part is an argument, not something I measured on the full model. What the tests did confirm is that restoring the original forward pass removed the difference completely.

I had missed this earlier because my cheap test couldn't show it. The 12-layer Gemma produced such low probabilities that nearly every answer hit a clamp in the loss function, so the loss barely moved whatever I did.

### The fix, and why I still withdrew it

With a limit that tight, the only reliable way to pass was a forward pass identical to the base, bit for bit. That meant giving up packing and every faster forward kernel. I kept the speedups in the backward pass, the optimizer and the communication, and added new ones there.

It worked. The first-step loss matched to the last digit on eight GPUs. The speedup fell to 1.148×. I had predicted 1.35–1.57× from a cut-down model on one GPU, which had enough memory to skip recomputation entirely. On the full model, the code could cut back on recomputation in only 20 of 98 steps, which is probably most of the gap.

The entry passed the kit's checks and was packaged and ready. But the gain was small, so I put the remaining hours into the writeups for the stronger entries and withdrew Gemma.

Going back through the recordings for this post turned up something I had got wrong at the time. Over the whole run, Gemma's average loss was 2.5% off the base, and I had noted that as a likely problem. But I had three runs of the *unmodified base*, and those differ from each other by 3.4%. The drift was within the base's own noise. This is what the three repeats are for.

In hindsight, it would probably have been better to change the benchmark, not the code. The regular fine-tuning benchmark has a loss far from zero, so its check would have tolerated normal rounding. I had priced that option at $40–50 and skipped it. The winning Gemma entry used fine-tuning.

> **Tip**: If a check is relative to a reference value, look at the reference value first. A percentage of something close to zero is a very strict limit.

### The entry I almost didn't submit

GPT-OSS nearly went the same way. Its speedup looked small next to the other two, and on the last evening I cut the submission down to Nemotron and Inkling. A few hours later, while publishing those, I changed my mind and added it back. That was cheap, because the work was already done, and it was about six hours before the deadline.

It won its track.

I had been making the wrong comparison. I judged GPT-OSS against my other models, when it was only ever going to be ranked against other GPT-OSS entries, which all started from the same well-optimized base. I had also looked only at speed, which is half of the score. The other half is for uniqueness, clean and small code, and the writeup, and I had put work into all of those. I don't know how the judges scored each part, but an entry that I had written off on one number turned out to be worth submitting.

## What I'd tell someone starting

1. **Work out what the score rewards before optimizing anything.** Ask how the number will be computed if the rules don't say. I made data preparation faster before I knew how little it would count.
2. **Profile first, and look for idle time.** My two largest gains came from work the GPU was *not* doing. Once the GPU is busy, look inside the kernels.
3. **Check which code ran before looking at how fast it ran.**
4. **Test short and long inputs, and more than one GPU family**, before turning anything on by default.
5. **Write the prediction down before the measurement.** When they disagree, either the model of the hardware or the benchmark is wrong, and both are worth knowing.
6. **Run the real correctness check on the real model early.** I ran Gemma's on the last day. A single step of it a week earlier could have changed the plan.
7. **Submit everything that passes.**

## Conclusion

A GPU optimization competition sounds like it should be about writing fast kernels, and some of it was. But the largest gains came from noticing that the GPU was waiting, and much of the lost time came from trusting measurements that weren't measuring what I thought.

What stands out most is how little transferred. A kernel is fast relative to a memory bandwidth, a cache size, a batch size and a particular distribution of tokens over experts. Change one of these and the answer can change sign. I don't think this means that you have to test everything everywhere. It means that you need to know *why* something is faster, because the reason is what tells you where it will stop being true.

The code for all three entries is public: [Nemotron](https://github.com/d-nyamkhuu/halo/tree/submit/opt-nemotron), [Inkling](https://github.com/d-nyamkhuu/halo/tree/submit/opt-inkling) and [GPT-OSS](https://github.com/d-nyamkhuu/halo/tree/submit/opt-gpt-oss). The [writeups](https://nyamkhuu-halo-optimization-writeups.static.hf.space/index.html) list every change with its measurement and limitations.

## Acknowledgments

Thanks to White Circle for organizing the competition and answering a steady stream of questions on Discord, and to the partners who provided credits. The submissions build on work by many others, in particular [QuACK](https://github.com/Dao-AILab/quack), FlashAttention, [DeepEP](https://github.com/deepseek-ai/DeepEP), Triton and Liger Kernel.
