"""Общая проверка входа для eval и будущего API."""
def validate_input(scenario_id, answer, known_ids):
    if scenario_id not in known_ids:
        return 'unknown_scenario'
    if not isinstance(answer, str) or not answer.strip():
        return 'empty_answer'
    if len(answer) > 2000:
        return 'answer_too_long'
    return None
