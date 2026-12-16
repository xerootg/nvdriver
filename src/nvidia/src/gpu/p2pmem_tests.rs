use super::*;

const M2: u64 = GRANULE;

fn run(offset: u64, len: u64) -> Range {
    Range::new(offset, len)
}

fn poisoned(offset: u64, len: u64) -> Range {
    Range {
        flags: RUN_POISONED,
        ..Range::new(offset, len)
    }
}

fn plan_vec(
    runs: &[Range],
    extents: &[Range],
    registered: u64,
    cap: u64,
) -> Result<(Plan, [Range; 8]), PlanError> {
    let mut out = [Range::default(); 8];
    plan(runs, extents, registered, cap, &mut out).map(|p| (p, out))
}

#[test]
fn nothing_registered_adds_the_whole_extent() {
    let (p, out) = plan_vec(&[], &[run(4 * M2, 3 * M2)], 0, 64 * M2).unwrap();
    assert_eq!(
        p,
        Plan {
            count: 1,
            added: 3 * M2
        }
    );
    assert_eq!(out[0], run(4 * M2, 3 * M2));
}

#[test]
fn fully_covered_extent_is_reused() {
    let runs = [run(0, 8 * M2)];
    let (p, _) = plan_vec(&runs, &[run(2 * M2, 4 * M2)], 8 * M2, 8 * M2).unwrap();
    assert_eq!(p, Plan { count: 0, added: 0 });
}

#[test]
fn partly_covered_extent_is_split_around_runs() {
    // runs [2,4) and [6,7) in 2 MiB units; extent [0,9)
    let runs = [run(2 * M2, 2 * M2), run(6 * M2, M2)];
    let (p, out) = plan_vec(&runs, &[run(0, 9 * M2)], 3 * M2, 64 * M2).unwrap();
    assert_eq!(p.count, 3);
    assert_eq!(p.added, 6 * M2);
    assert_eq!(
        &out[..3],
        &[run(0, 2 * M2), run(4 * M2, 2 * M2), run(7 * M2, 2 * M2)]
    );
}

#[test]
fn adjacent_extents_merge_into_one_run() {
    let ext = [run(0, M2), run(M2, 2 * M2)];
    let (p, out) = plan_vec(&[], &ext, 0, 64 * M2).unwrap();
    assert_eq!(
        p,
        Plan {
            count: 1,
            added: 3 * M2
        }
    );
    assert_eq!(out[0], run(0, 3 * M2));
}

#[test]
fn overlapping_and_repeated_extents_are_added_once() {
    let ext = [run(4 * M2, 2 * M2), run(0, 8 * M2), run(4 * M2, 2 * M2)];
    let (p, out) = plan_vec(&[], &ext, 0, 64 * M2).unwrap();
    assert_eq!(p.added, 8 * M2);
    let mut covered = [false; 8];
    for r in &out[..p.count] {
        for g in (r.offset / M2)..(r.end().unwrap() / M2) {
            assert!(!covered[g as usize], "granule {g} planned twice");
            covered[g as usize] = true;
        }
    }
    assert!(covered.iter().all(|&c| c));
}

#[test]
fn unaligned_or_empty_extent_is_refused() {
    for bad in [
        run(0x1000, M2),
        run(0, M2 + 0x1000),
        run(0, 0),
        run(u64::MAX - M2 + 1, M2),
        run(64 << 10, 64 << 10),
    ] {
        assert_eq!(
            plan_vec(&[], &[bad], 0, u64::MAX).unwrap_err(),
            PlanError::Unaligned,
            "{bad:?}"
        );
    }
}

#[test]
fn cap_counts_registered_and_new_bytes() {
    let runs = [run(0, 4 * M2)];
    // exactly at the cap is fine
    let (p, _) = plan_vec(&runs, &[run(0, 6 * M2)], 4 * M2, 6 * M2).unwrap();
    assert_eq!(p.added, 2 * M2);
    // one granule over is not
    assert_eq!(
        plan_vec(&runs, &[run(0, 7 * M2)], 4 * M2, 6 * M2).unwrap_err(),
        PlanError::Cap
    );
    // reuse never hits the cap, even with the cap already reached
    assert!(plan_vec(&runs, &[run(M2, M2)], 4 * M2, 4 * M2).is_ok());
    // cap 0 (the feature off) refuses anything new
    assert_eq!(
        plan_vec(&[], &[run(0, M2)], 0, 0).unwrap_err(),
        PlanError::Cap
    );
}

#[test]
fn poisoned_run_refuses_overlapping_binds_only() {
    let runs = [poisoned(4 * M2, 2 * M2)];
    assert_eq!(
        plan_vec(&runs, &[run(5 * M2, M2)], 2 * M2, 64 * M2).unwrap_err(),
        PlanError::Busy
    );
    assert_eq!(
        plan_vec(&runs, &[run(0, 8 * M2)], 2 * M2, 64 * M2).unwrap_err(),
        PlanError::Busy
    );
    let (p, out) = plan_vec(&runs, &[run(6 * M2, M2)], 2 * M2, 64 * M2).unwrap();
    assert_eq!(p.count, 1);
    assert_eq!(out[0], run(6 * M2, M2));
}

#[test]
fn too_many_new_runs_is_refused() {
    let mut out = [Range::default(); 2];
    let ext = [run(0, M2), run(4 * M2, M2), run(8 * M2, M2)];
    assert_eq!(
        plan(&[], &ext, 0, 64 * M2, &mut out).unwrap_err(),
        PlanError::TooMany
    );
}

#[test]
fn errno_values() {
    assert_eq!(PlanError::Unaligned.errno(), -22);
    assert_eq!(PlanError::Busy.errno(), -16);
    assert_eq!(PlanError::Cap.errno(), -28);
    assert_eq!(PlanError::TooMany.errno(), -28);
}
