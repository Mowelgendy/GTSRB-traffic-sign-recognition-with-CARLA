#!/usr/bin/env python3
"""Create the labels, milestones and issues of the project on GitHub.

Needs the GitHub CLI (https://cli.github.com), logged in with `gh auth login`.
Run it from anywhere inside the cloned repository.

See the issues without creating anything:

    python tools/create_issues.py --list
    python tools/create_issues.py --only M1-01 --dry-run

Create issues one at a time, looking at each one first:

    python tools/create_issues.py --phase 1 --interactive
    python tools/create_issues.py --only M1-01 M1-02

Each issue is assigned to the GitHub user written for its member in
tools/team.json (leader issues go to Member 1).

Safe to run again: existing labels are updated, and milestones and issues
with the same title are skipped.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

MILESTONES = {
    0: "Phase 0 Setup",
    1: "Phase 1 Baselines",
    2: "Phase 2 Build",
    3: "Phase 3 Integrate",
    4: "Phase 4 Report and delivery",
}

LABELS = [
    ("member-1", "1D76DB", "Member 1: classifier"),
    ("member-2", "0E8A16", "Member 2: detector and pipeline"),
    ("member-3", "FBCA04", "Member 3: CARLA"),
    ("leader", "5319E7", "Leader tasks"),
    ("phase-0", "C5DEF5", "Setup"),
    ("phase-1", "C5DEF5", "Baselines"),
    ("phase-2", "C5DEF5", "Build"),
    ("phase-3", "C5DEF5", "Integrate"),
    ("phase-4", "C5DEF5", "Report and delivery"),
    ("optional", "EDEDED", "Nice to have"),
    ("blocker", "B60205", "Blocks someone else"),
]

OWNER = {"L": "Leader", "M1": "Member 1", "M2": "Member 2", "M3": "Member 3"}
LABEL_OF = {"L": "leader", "M1": "member-1", "M2": "member-2", "M3": "member-3"}
BRANCH = {"L": "main (setup) or the leader's own member branch", "M1": "m1-classifier",
          "M2": "m2-detector", "M3": "m3-carla"}

# (id, phase, title, [done when ...], optional)
ISSUES = [
    # ---------------- leader ----------------
    ("L-01", 0, "Create the repository and the skeleton on main",
     ["Repository exists and the teammates are collaborators",
      "Folders, README, .gitignore and requirements.txt are on main"], False),
    ("L-02", 0, "Add the shared code",
     ["common/interface.py, common/dummies.py and common/class_map.csv are on main",
      "python -c \"from common.interface import classify\" runs",
      "The dummies return the right types"], False),
    ("L-03", 0, "Create the member branches and protect main",
     ["m1-classifier, m2-detector and m3-carla exist and were created after the skeleton commit",
      "main requires a reviewed pull request, or the rule is agreed in the group"], False),
    ("L-04", 0, "Create labels, milestones, issues, templates and the shared drive",
     ["Every issue exists with owner, label and milestone",
      "Issue and pull request templates are on main",
      "The shared drive link is in the README",
      "All three members cloned the repository, checked out their branch and ran the dummy import"], False),
    ("L-05", 1, "Review and merge the Phase 1 pull requests, tick the gate",
     ["Three pull requests merged", "Phase 1 gate checklist ticked"], False),
    ("L-06", 2, "Review and merge the Phase 2 pull requests, tick the gate",
     ["Three pull requests merged", "Phase 2 gate checklist ticked"], False),
    ("L-07", 3, "Review and merge the Phase 3 pull requests, tick the gate",
     ["Three pull requests merged", "Phase 3 gate checklist ticked"], False),
    ("L-08", 4, "Final integration check on a fresh clone",
     ["The integration commands from the team plan all run",
      "Every result CSV and figure needed by the report exists"], False),
    ("L-09", 4, "Assemble the report, final README and release",
     ["The report merges the three chapters",
      "The README explains how to run everything",
      "main is tagged v1.0",
      "The submission is sent"], False),
    # ---------------- member 1: classifier ----------------
    ("M1-01", 1, "Explore GTSRB and write classifier/data.py",
     ["Loader returns train, validation and test datasets at 64 x 64",
      "Split by track is saved to a file",
      "Sample grid and class-count chart are saved to report/figures/m1_dataset.png",
      "common/class_map.csv has all 43 names"], False),
    ("M1-02", 1, "Baseline model and training script",
     ["model.py has SmallCNN with ReLU", "augment.py has none and basic",
      "train.py runs with --optim", "curves.png and test accuracy are saved",
      "Weights are on the shared drive"], False),
    ("M1-03", 1, "Real classify(crop) in classifier/infer.py",
     ["from classifier.infer import classify returns (int, float) for an RGB crop of any size",
      "Weights link is in classifier/README.md", "Phase 1 pull request merged"], False),
    ("M1-04", 2, "Augmentation ablation",
     ["strong augmentation added",
      "none vs basic vs strong results are in report/results/classifier.csv"], False),
    ("M1-05", 2, "Optimizers and ResNet-18",
     ["Adam vs RMSprop vs AdamW compared in report/results/classifier_optimizers.csv",
      "ResNet-18 transfer learning trained",
      "Early stopping, dropout and weight decay in use",
      "Final model chosen and its weights replace the baseline"], False),
    ("M1-06", 2, "Evaluation script classifier/evaluate.py",
     ["Overall accuracy, per-class accuracy, confusion matrix, robustness table and ms per image are saved",
      "Train-versus-validation gap is reported", "Phase 2 pull request merged"], False),
    ("M1-07", 3, "Image enhancement classifier/enhance.py",
     ["analyze and enhance work", "Thresholds are in enhance_config.json",
      "Enhancement is wired into classify",
      "Robustness table with and without enhancement",
      "Before and after figure"], False),
    ("M1-08", 3, "Fine-tune on CARLA crops",
     ["finetune_carla.py runs on data/carla/crops",
      "Accuracy on CARLA crops before and after, and GTSRB accuracy after, are in the results CSV",
      "best_carla.pt is on the drive"], False),
    ("M1-09", 3, "Optional: BelgiumTS cross-dataset test",
     ["Classifier tested on the BelgiumTS overlapping classes",
      "Row added to the cross-dataset table", "Phase 3 pull request merged"], True),
    ("M1-10", 4, "Report chapter: dataset and classifier",
     ["Chapter covers dataset, model, optimizers, overfitting, enhancement and results with figures",
      "Merged into the shared report"], False),
    # ---------------- member 2: detector and pipeline ----------------
    ("M2-01", 1, "Convert GTSDB to YOLO format",
     ["prepare_gtsdb.py writes images, labels and data_gtsdb.yaml with one class sign",
      "Split is saved to a file", "Image and label counts match",
      "Five drawn boxes checked by eye"], False),
    ("M2-02", 1, "Baseline detector training",
     ["train.py trains a small YOLO model on GTSDB",
      "Precision, recall and mAP are noted", "best.pt is on the shared drive"], False),
    ("M2-03", 1, "detect and run_pipeline",
     ["detector/infer.py returns Box objects above the threshold",
      "detector/pipeline.py crops with margin and calls classify",
      "Returns an empty list when no sign is found",
      "Works with the dummy classifier on a GTSDB image", "Phase 1 pull request merged"], False),
    ("M2-04", 2, "Improve and evaluate the detector",
     ["Image size and epochs tuned on validation",
      "detector/evaluate.py reports precision, recall, mAP and frames per second on GTSDB validation in report/results/detector.csv"], False),
    ("M2-05", 2, "Visualization and demo",
     ["visualize.py draws boxes with names and confidences",
      "demo.py writes an annotated MP4 from a video or frames",
      "Real classify is used once Member 1's weights are on main"], False),
    ("M2-06", 2, "End-to-end evaluation",
     ["A detection is correct when IoU is at least 0.5 and the class matches",
      "Precision and recall on GTSDB are saved", "Phase 2 pull request merged"], False),
    ("M2-07", 3, "Fine-tune the detector on CARLA frames",
     ["finetune_carla.py runs on data/carla",
      "Detector metrics on CARLA before and after are in the results CSV",
      "best_carla.pt is on the drive"], False),
    ("M2-08", 3, "Optional: extra detector data",
     ["Mapillary or other extra data tested", "Effect on CARLA metrics recorded"], True),
    ("M2-09", 3, "Final pipeline run and demo video",
     ["Pipeline speed in frames per second recorded with the device named",
      "Annotated demo video and a few success and failure frames saved",
      "Phase 3 pull request merged"], False),
    ("M2-10", 4, "Report chapter: detector and pipeline",
     ["Chapter covers detector, pipeline, evaluation rule, results and example frames",
      "Merged into the shared report"], False),
    # ---------------- member 3: CARLA ----------------
    ("M3-01", 1, "Install CARLA and write the README",
     ["Server starts", "A test script connects and spawns a car",
      "carla_sim/README.md states the CARLA version, the Python version, install steps and known problems"], False),
    ("M3-02", 1, "Sign inventory and class map",
     ["inspect_signs.py writes sign_inventory.csv for the candidate maps",
      "The chosen map and the overlapping classes are written in the README",
      "The carla_blueprint column of common/class_map.csv is filled"], False),
    ("M3-03", 1, "First collection script and sample data",
     ["collect.py saves frames, YOLO labels, frames.csv and crops_index.csv",
      "About 200 labeled frames are on the shared drive with a format README",
      "Member 2 confirms the sample loads", "Phase 1 pull request merged"], False),
    ("M3-04", 2, "Full dataset collection",
     ["At least 2,000 frames", "Clear, rain, fog and night weather; two maps if signs allow",
      "Each driving run has a run_id; splits are by run and saved",
      "Sign counts per class are reported", "Dataset is on the drive"], False),
    ("M3-05", 2, "Experiment harness",
     ["experiments.py evaluates by weather and distance bins and writes report/results/sim_to_real.csv",
      "test_with_dummies.py proves it runs with the dummy functions"], False),
    ("M3-06", 2, "Live test script",
     ["run_live.py shows boxes with name and confidence",
      "Each sign is printed once after 3 consecutive frames",
      "Predictions are logged to a CSV", "Tested with the dummies",
      "Phase 2 pull request merged"], False),
    ("M3-07", 3, "Real models in CARLA, before fine-tuning",
     ["experiments.py runs with the real models from main", "Results and figures saved"], False),
    ("M3-08", 3, "Real models in CARLA, after fine-tuning",
     ["The same experiments rerun with the CARLA-fine-tuned weights",
      "Before and after compared by weather and distance"], False),
    ("M3-09", 3, "Live demo video and live recognition rate",
     ["Demo video recorded",
      "For each ground-truth sign passed, whether it was announced correctly is scored per sign type and weather",
      "Phase 3 pull request merged"], False),
    ("M3-10", 4, "Report chapter: CARLA and sim-to-real",
     ["Chapter covers the CARLA setup, dataset, sim-to-real gap, live test and limits",
      "Merged into the shared report"], False),
]


def prefix(issue_id):
    return issue_id.split("-")[0]


def issue_title(issue_id, title):
    return f"[{issue_id}] {title}"


def issue_body(issue_id, phase, title, done, optional):
    p = prefix(issue_id)
    lines = [
        f"**ID:** {issue_id}",
        f"**Owner:** {OWNER[p]}",
        f"**Phase:** {phase}",
        f"**Branch:** {BRANCH[p]}",
        "",
        "**What to do**",
        f"{title}. The technical details are in the detailed spec of this member in the team plan.",
        "",
        "**Done when**",
    ]
    lines += [f"- [ ] {item}" for item in done]
    lines += [
        "- [ ] Code runs from the repository root",
        "- [ ] Pushed to my branch and included in the phase pull request",
    ]
    if optional:
        lines += ["", "_Optional: do it only if the required issues of the phase are done._"]
    return "\n".join(lines)


def gh(args, dry_run, capture=False):
    cmd = ["gh"] + args
    if dry_run:
        print("DRY RUN:", " ".join(repr(a) if " " in a else a for a in cmd[:6]), "...")
        return ""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"gh failed: {' '.join(cmd[:5])} ...\n{result.stderr.strip()}")
    return result.stdout if capture else ""


TEAM_FILE = Path(__file__).with_name("team.json")


def load_team():
    try:
        return json.loads(TEAM_FILE.read_text())
    except (OSError, ValueError):
        return {}


def assignee_for(issue_id, team):
    """Leader issues (L-xx) go to Member 1, because the leader is Member 1."""
    key = "M1" if prefix(issue_id) == "L" else prefix(issue_id)
    return (team.get(key) or "").strip()


def show(issue, team):
    issue_id, phase, title, done, optional = issue
    labels = [LABEL_OF[prefix(issue_id)], f"phase-{phase}"] + (["optional"] if optional else [])
    print("=" * 70)
    print("Title:     ", issue_title(issue_id, title))
    print("Labels:    ", ", ".join(labels))
    print("Milestone: ", MILESTONES[phase])
    print("Assignee:  ", assignee_for(issue_id, team) or "(nobody: fill tools/team.json)")
    print("-" * 70)
    print(issue_body(issue_id, phase, title, done, optional))
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="OWNER/REPO (default: the repo of the current folder)")
    ap.add_argument("--list", action="store_true", help="list all issues (id, phase, title) and stop")
    ap.add_argument("--only", nargs="+", metavar="ID", help="only these issues, for example M1-01 L-05")
    ap.add_argument("--phase", type=int, choices=sorted(MILESTONES), help="only the issues of this phase")
    ap.add_argument("--interactive", action="store_true", help="show each issue and ask before creating it")
    ap.add_argument("--dry-run", action="store_true", help="show the issues, create nothing on GitHub")
    args = ap.parse_args()
    repo_args = ["--repo", args.repo] if args.repo else []

    team = load_team()
    selected = [i for i in ISSUES
                if (not args.only or i[0] in args.only) and (args.phase is None or i[1] == args.phase)]
    if args.only:
        unknown = set(args.only) - {i[0] for i in ISSUES}
        if unknown:
            sys.exit(f"Unknown issue id(s): {', '.join(sorted(unknown))}")
    if not selected:
        sys.exit("No issue matches.")

    if args.list:
        for issue_id, phase, title, _done, optional in selected:
            print(f"{issue_id:6} phase {phase}  {title}{'  (optional)' if optional else ''}")
        print(f"{len(selected)} issues")
        return

    if args.dry_run:
        repo = args.repo or "OWNER/REPO"
        existing_milestones, existing_issues = set(), set()
    else:
        repo = args.repo or gh(["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"], False, True).strip()
        existing_milestones = set(gh(["api", f"repos/{repo}/milestones?state=all&per_page=100", "-q", ".[].title"], False, True).split("\n"))
        out = gh(["issue", "list", "--state", "all", "--limit", "500", "--json", "title"] + repo_args, False, True)
        existing_issues = {i["title"] for i in json.loads(out or "[]")}

    print(f"Repository: {repo}")
    if not args.dry_run:
        # labels and milestones are harmless and shared by all issues
        for name, color, desc in LABELS:
            gh(["label", "create", name, "--color", color, "--description", desc, "--force"] + repo_args, False)
        for number, title in MILESTONES.items():
            if title not in existing_milestones:
                gh(["api", f"repos/{repo}/milestones", "-f", f"title={title}"], False)

    created = 0
    for issue in selected:
        issue_id, phase, title, done, optional = issue
        full_title = issue_title(issue_id, title)
        if full_title in existing_issues:
            print(f"skip (already exists): {full_title}")
            continue
        show(issue, team)
        if args.dry_run and not args.interactive:
            continue
        if args.interactive:
            answer = input("Create this issue? [y] yes  [n] skip  [q] quit: ").strip().lower()
            if answer == "q":
                break
            if answer != "y":
                print("skipped")
                continue
        if args.dry_run:
            print("(dry run: nothing created)")
            continue
        labels = [LABEL_OF[prefix(issue_id)], f"phase-{phase}"] + (["optional"] if optional else [])
        who = assignee_for(issue_id, team)
        gh(["issue", "create", "--title", full_title,
            "--body", issue_body(issue_id, phase, title, done, optional),
            "--label", ",".join(labels), "--milestone", MILESTONES[phase]]
           + (["--assignee", who] if who else []) + repo_args, False)
        created += 1
        print(f"created: {full_title}")
    print(f"Done. {created} issue(s) created.")


if __name__ == "__main__":
    main()
