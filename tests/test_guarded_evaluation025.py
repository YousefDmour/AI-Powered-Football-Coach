from experiments.possession.evaluate_guarded_025 import acceptance


def score(correct=3, false=4):
    return {'sample_metrics': {'owner': {'correct': correct}, 'no_controller': {'false_assignments': false}}}


def changes():
    return {key: {'new_wrong': [], 'lost_previously_correct': []} for key in ('owner', 'team')} | {'no_controller': {'new_false_assignments': []}}


def test_reduced_false_assignments_pass_only_without_lost_correct_controllers():
    transition = changes()
    assert acceptance(score(), score(false=3), transition, require_improvement=True)['passed']
    transition['owner']['lost_previously_correct'] = ['previously_correct_current_owner']
    assert not acceptance(score(), score(correct=2, false=3), transition, require_improvement=True)['passed']


def test_less_error_total_does_not_hide_a_new_false_assignment_on_another_frame():
    transition = changes(); transition['no_controller']['new_false_assignments'] = ['new_error']
    assert not acceptance(score(), score(false=3), transition, require_improvement=True)['passed']


def test_unchanged_results_are_not_a_development_gain_but_can_pass_regression():
    assert not acceptance(score(), score(), changes(), require_improvement=True)['passed']
    assert acceptance(score(), score(), changes(), require_improvement=False)['passed']
