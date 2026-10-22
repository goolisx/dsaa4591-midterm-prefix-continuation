"""Run bounded deployment diagnostics or one calibration-only pilot episode.

This entry point deliberately cannot dispatch dev/test tasks. Every invocation
requires a new output directory; all paid invocations share one durable ledger.
Run from the bench venv with PYTHONPATH pointing to this directory.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from fyp_pilot.protocol import stable_seed
from fyp_pilot.openrouter_bridge import EXTERNAL_PROFILE_NAMES, OpenRouterBridge


DESIGN = 'design-v3.4-a100-smoke'
CALIBRATION_DESIGN = 'design-v3.4-a100-calibration'
STRUCTURED_PROFILE = 'glm53-structured-user-v1'
STRUCTURED_GOAL_PROFILE = 'glm53-structured-user-v2'
# Version selection and allowed entry-point combinations live in one table.
# Historical profiles keep their original design and seed namespaces. The new
# simulator's explicit control interface is a separate experimental condition.
PROFILE_DESIGNS = {
    'openai-v3.1': {
        'smoke': DESIGN, 'calibration': None, 'expanded_context': False,
        'strict_episode_configuration': False, 'external_acceptance': {}, 'controlled_wiring': {},
    },
    'deepseek-v41-1017': {
        'smoke': DESIGN, 'calibration': None, 'expanded_context': True,
        'strict_episode_configuration': False,
        'external_acceptance': {
            'official-v2.0.0': 'design-v3.2-a100-deepseek-smoke',
            'multi-item-fix-v1': 'design-v3.4-a100-external-acceptance'},
        'controlled_wiring': {'official-v2.0.0': 'design-v3.4-controlled-schemafix'},
    },
    'deepseek-v41-1017-guarded': {
        'smoke': DESIGN, 'calibration': CALIBRATION_DESIGN, 'expanded_context': True,
        'strict_episode_configuration': True,
        'external_acceptance': {
            'official-v2.0.0': 'design-v3.4-a100-external-acceptance',
            'multi-item-fix-v1': 'design-v3.4-a100-external-acceptance'},
        'controlled_wiring': {'multi-item-fix-v1': 'design-v3.4-guarded-controlled-wiring'},
    },
    STRUCTURED_PROFILE: {
        'smoke': 'design-v3.5-a100-smoke', 'calibration': 'design-v3.5-a100-calibration',
        'expanded_context': True, 'strict_episode_configuration': True,
        'external_acceptance': {'multi-item-fix-v1': 'design-v3.5-a100-external-acceptance'},
        'controlled_wiring': {'multi-item-fix-v1': 'design-v3.5-structured-controlled-wiring'},
    },
    STRUCTURED_GOAL_PROFILE: {
        'smoke': 'design-v3.6-a100-smoke', 'calibration': 'design-v3.6-a100-calibration',
        'expanded_context': True, 'strict_episode_configuration': True,
        'external_acceptance': {'multi-item-fix-v1': 'design-v3.6-a100-external-acceptance'},
        'controlled_wiring': {'multi-item-fix-v1': 'design-v3.6-structured-controlled-wiring'},
    },
}
CAL_IDS = {'21', '23', '26', '59', '64', '66', '68', '80', '104', '105'}
CONTEXT_PROFILES = {
    'original-16k': {'input_tokens': 7680, 'combined_tokens': 15872, 'max_model_len': 16384},
    'expanded-24k': {'input_tokens': 16384, 'combined_tokens': 24576, 'max_model_len': 24576},
}


def design_for_profile(profile, *, purpose='smoke', environment_profile='official-v2.0.0'):
    """Resolve only explicitly supported conditions; never infer a new version."""
    configuration = PROFILE_DESIGNS.get(profile)
    design = configuration.get(purpose) if configuration else None
    if isinstance(design, dict):
        design = design.get(environment_profile)
    if not isinstance(design, str):
        raise ValueError('Unsupported external profile, purpose or environment combination')
    return design


def profiles_for_purpose(purpose):
    return tuple(name for name, configuration in PROFILE_DESIGNS.items() if configuration.get(purpose))


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n')


def credentials(path):
    """Only read the explicitly named credential file; never log its contents."""
    if path is None:
        return
    if path.stat().st_mode & 0o077:
        raise ValueError('Credential file must be readable only by its owner')
    keys = [line.split('=', 1)[1].strip() for line in path.read_text().splitlines()
            if line.startswith('OPENROUTER_API_KEY=')]
    if len(keys) != 1 or not keys[0]:
        raise ValueError('Explicit credential file must contain exactly one nonempty OpenRouter key')
    os.environ['OPENROUTER_API_KEY'] = keys[0]


def source_snapshot():
    source = Path(__file__).resolve().parent
    files = [Path(__file__).resolve(), *sorted((source / 'fyp_pilot').glob('*.py'))]
    return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


class RunPilotError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def existing_shared_ledger(path, *, limit_usd='4.50'):
    """Open the existing accounting history; never bootstrap a new run ledger."""
    from fyp_pilot.transport import CostLedger
    if not path.is_file():
        raise RunPilotError('existing_shared_ledger_required')
    if Decimal(limit_usd) != Decimal('4.50'):
        raise RunPilotError('shared_ledger_limit_must_be_4_50')

    class ExistingLedger(CostLedger):
        def _save(self, data):
            # CostLedger calls _save under its lock. Fail even if the file was
            # removed after the precheck; never initialize replacement history.
            if not self.path.is_file():
                raise RunPilotError('existing_shared_ledger_required')
            return super()._save(data)

    return ExistingLedger(path, limit_usd=limit_usd)
