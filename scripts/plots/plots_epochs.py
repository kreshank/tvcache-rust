"""Plot cache reuse across the captured rollout epochs."""
from common import Run, color, label, legend, main, num, ordered, percentage, read_csv, select_budget, workload_label


def render(args):
    run = Run(args)
    keys = {(row["workload"], row["policy"], num(row, "budget_mib")) for row in run.rows}
    rows = read_csv(run.source / "epochs.csv", [
        "engine", "snapshots", "workload", "policy", "budget_mib", "epoch", "hit_rate",
        "carried_hit_rate", "reset_hit_rate",
    ])
    groups = {}
    for row in rows:
        workload, policy, budget = row["workload"], row["policy"], num(row, "budget_mib")
        if ((workload, policy, budget) in keys and budget > 0
                and row["engine"] == args.engine and (row["snapshots"] == "True") == (args.snapshots == "on")):
            groups.setdefault(workload, []).append(row)

    selected = {workload: select_budget(group, args.budget_position) for workload, group in groups.items()}
    run.rows = [row for _, group in selected.values() for row in group]
    if not run.rows:
        raise ValueError("epoch plots require a positive tested budget with epoch data for the selected mode")
    fig, panels = run.grid("Value hit rate by rollout epoch")
    highest_rate = max(num(row, field) for row in run.rows
                       for field in ("hit_rate", "carried_hit_rate", "reset_hit_rate"))
    upper_limit = min(1, max(.1, 1.12 * highest_rate))
    for ax, workload in panels:
        budget, group = selected[workload]
        for policy in ordered(group):
            points = sorted((row for row in group if row["policy"] == policy), key=lambda row: num(row, "epoch"))
            ax.plot([num(row, "epoch") + 1 for row in points], [num(row, "hit_rate") for row in points],
                    marker="o", ms=3, lw=1.5, color=color(policy), label=label(policy))
        references = {num(row, "epoch") + 1: row for row in group}
        xs = sorted(references)
        for field, reference_label, style in [
            ("carried_hit_rate", "Exact history · retained", "--"),
            ("reset_hit_rate", "Exact history · reset each epoch", ":"),
        ]:
            ax.plot(xs, [num(references[x], field) for x in xs], color="#333333", ls=style, label=reference_label)
        ax.set_title(f"{workload_label(workload)} · {budget:g} MiB")
        ax.set_xlabel("Rollout epoch")
        ax.set_xticks(xs)
        ax.set_ylabel("Value hit rate")
        ax.set_ylim(0, upper_limit)
        percentage(ax)
    legend(fig, panels[0][0])
    return [run.save(fig, "epochs/hit_rate", run.rows,
        "Policy replay retains cache entries across epochs. Rates use tool calls within each captured epoch.\n"
        "Reference lines show unlimited exact-history reuse with the cache retained or reset at each epoch boundary.")]


if __name__ == "__main__":
    main(render)
