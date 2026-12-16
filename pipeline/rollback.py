"""Production rollback only to an earlier, actually promoted and approved version."""
import argparse
import os

NAME = 'SearchQuestClassifier'


def rollback(client, target):
    current = client.get_model_version_by_alias(NAME, 'production')
    previous = client.get_model_version(NAME, str(target))
    if int(previous.version) >= int(current.version):
        raise ValueError('Target must be an earlier version')
    if previous.tags.get('quality_gate') != 'PASS' or previous.tags.get('release_status') != 'promoted':
        raise ValueError('Rollback blocked: target was not approved and promoted')
    client.set_registered_model_alias(NAME, 'production', previous.version)
    return str(current.version), str(previous.version)


if __name__ == '__main__':
    from mlflow import MlflowClient
    p = argparse.ArgumentParser()
    p.add_argument('--version', required=True)
    a = p.parse_args()
    old, new = rollback(MlflowClient(tracking_uri=os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5001')), a.version)
    print(f'ROLLBACK {old} -> {new}; restart production service and run smoke test')
