# Synthetic depression-screening dialogue generator

A multi-agent LLM framework that generates synthetic doctor–patient
conversations for DSM-5 depression screening. Each conversation comes with
ground-truth symptom labels, so the output can be used to train and evaluate
machine-learning models for mental-health applications.

Every patient is simulated. The repository contains no real patient data.

Developed at the AI2Lab, University of Calgary.

## How it works

Five LLM agents work in two phases.

1. **Profile generation.** A patient profile is sampled from structured
   dimensions: a Big Five personality template, voice style (verbosity,
   expressiveness, trust, intellect), symptom frequencies for each DSM-5
   depression criterion, episode density, age, and life context. A
   *background writer* agent turns the profile into a short life history.
2. **Conversation.** Two manager–agent pairs run the screening dialogue.
   - The *doctor manager* decides what the doctor should do next (ask the
     next DSM-5 question, follow up, build rapport); the *doctor* agent says
     it, in one of several personas.
   - The *patient manager* reads the full profile and the conversation so
     far and decides how the patient should respond (directness, disclosure
     level, tone, what to reveal and what to hold back); the *patient* agent
     writes the reply under those constraints.

Separating the decision about how a character behaves from the writing of
their speech keeps personas from drifting toward a generic voice over a long
conversation. Because both sides respond to each other, dynamics such as a
guarded patient opening up to a warm doctor emerge without being scripted.

The design, related work, example dialogues, and limitations are written up
in [documentation/PROJECT_REPORT.md](documentation/PROJECT_REPORT.md).

## Quick start

Requires Python 3.8 or later and an OpenAI API key.

```bash
pip install openai-agents python-dotenv
```

Set the key in your environment, or put `OPENAI_API_KEY=...` in a `.env`
file at the repository root.

```bash
# Sample and print a patient profile. Makes no API calls.
python -m synthetic_datagen.cli --test-profile --seed 42

# Generate one full session.
python -m synthetic_datagen.cli --num-sessions 1 --seed 42

# Force parts of the configuration.
python -m synthetic_datagen.cli --num-sessions 1 \
  --forced-template NEUROTICISM_HIGH --forced-persona warm_validating
```

Run `python -m synthetic_datagen.cli --help` for every option. The default
model is set in `synthetic_datagen/config.py`.
[documentation/QUICKSTART_GUIDE.md](documentation/QUICKSTART_GUIDE.md) walks
through each mode with example output.

## Output

Each session writes three JSON files under `outputs/`:

| File | Contents |
|---|---|
| `transcripts/transcript_AGENT_<id>.json` | The dialogue, the patient profile, and the ground-truth symptom labels |
| `logs/session_AGENT_<id>_raw.json` | Every intermediate output, including each manager decision |
| `prompt_traces/prompttrace_AGENT_<id>.json` | Every prompt sent to every agent |

The `outputs/` folder in this repository holds example sessions.

## Layout

```
synthetic_datagen/
  cli.py              command-line entry point
  config.py           model and generation settings
  data/               personality templates, symptom pools, questionnaire, life contexts
  generation/         profile sampling, manager logic, background writer, session runner
  prompts/            prompts for the five agents and the doctor personas
  utils/              output writers
documentation/        project report, codebase documentation, quick-start guide
outputs/              example transcripts, raw logs, and prompt traces
```

## Limitations

Generation is slow and costs API credits per session, the output is text
only, and occasional generation artifacts need filtering. See section 11 of
the project report.
