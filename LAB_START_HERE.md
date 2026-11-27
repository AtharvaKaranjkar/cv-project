# Start Here: First Session in the Lab

For Atharva and the team. This is the human side. Claude Code follows CLAUDE.md and PLAN.md.

## Before you leave home

- Have your Claude Pro (or higher) login ready. Claude Code needs a paid plan.
- Have your GitHub login ready. Create an empty private repository named `gainnet` on your GitHub account (no README, no .gitignore).
- Make a Kaggle account (needed for the DeepGlobe download) and, from Kaggle account settings, create an API token (`kaggle.json`). Keep it private.
- Download this kit (CLAUDE.md, PLAN.md, LAB_START_HERE.md) to a USB stick or keep it in the chat so you can download it on the lab PC.

## At the lab PC (about 30 minutes)

1. **Ask the lab staff two things:** can you install software in your account, and do programs keep running when you lock the screen (not log out)? Training runs for hours. Also ask whether the GPU is shared.
2. **Check the machine:** open PowerShell and run `nvidia-smi`. Note the GPU name and memory. Check free disk space (you need about 80 GB).
3. **Install Git for Windows** (git-scm.com). Default options are fine.
4. **Install 7-Zip** (7-zip.org), needed to unpack the Inria dataset.
5. **Install Claude Code:** copy the Windows install command from the official setup page, code.claude.com/docs/en/setup, and run it in PowerShell. No administrator rights are needed.
6. **Make the project folder** with a short path, for example `C:\work\gainnet`, and copy CLAUDE.md, PLAN.md and LAB_START_HERE.md into it.
7. **Connect GitHub:** in that folder, run `git init`, then link it to your empty `gainnet` repository. Sign in to GitHub when asked (you type your own credentials).
8. **Start Claude Code:** in PowerShell, `cd C:\work\gainnet` then `claude`. Log in through the browser when asked.

## Your first message to Claude Code

Copy this in:

> Read CLAUDE.md and PLAN.md completely. Then summarise in ten lines what the project is, what the rules are and what Day 1 involves, and list anything you need from me. After I confirm, start Day 1 of PLAN.md Section 17: record the hardware, set up the Python environment, create the repository structure, and start the Inria download first because it is the largest. Ask me before any download over 1 GB and before anything that needs my credentials.

Check its summary. If it gets something wrong, correct it before it starts.

## During the day

- Approve commands when asked. Read what it is about to run; refuse anything that deletes files you care about.
- When it needs the Kaggle token, place `kaggle.json` yourself where it tells you (usually `C:\Users\<you>\.kaggle\kaggle.json`). Never paste the token into the chat.
- Long training runs open in a separate window and write a log file. Claude Code will tell you the log path. You can close Claude Code and the training keeps running.
- Useful prompts:
  - "What is running now, and how far along is it?"
  - "Run the pilot (PLAN.md Section 6) and tell me if anything fails."
  - "We reached Gate 0. Show me the numbers and what the rule says."
  - "Update STATUS.md; I am leaving for the day."

## Before you leave the lab

1. Ask Claude Code to update STATUS.md and commit and push.
2. Make sure training windows are still running and note the log paths.
3. **Lock the screen (Windows key + L). Do not log out or shut down** if training is running.
4. If no training is running: type `/logout` in Claude Code, sign out of GitHub in the browser, and log out of Windows.
5. At the end of the project, delete `kaggle.json` from the lab PC.

## Next session

Open PowerShell, `cd C:\work\gainnet`, run `claude`, and say:

> Read STATUS.md, CLAUDE.md and PLAN.md. Check the logs of anything that was running. Tell me where we are and propose today's steps from PLAN.md Section 17.

## Team members working on other computers

Roles R3 and R4 (PLAN.md Section 17) can work on their own laptops with Claude Code on the same GitHub repository, using the synthetic gain table until the real tables exist. Pull before starting and push when done, so work does not collide.

## When to bring things back to the main chat

- After Gate 1 (headroom): send the numbers in `docs/gates.md`. This is a good moment to show your professor the headroom plot and the plan.
- After the test run: send the results package (PLAN.md Section 18) for writing the paper.
