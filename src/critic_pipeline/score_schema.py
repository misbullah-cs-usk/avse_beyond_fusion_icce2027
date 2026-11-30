import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CriticScore:
    intelligibility: float
    noise_suppression: float
    speaker_preservation: float
    distortion: float
    content_fidelity: float
    av_synchronization: float | None
    overall_quality: float
    improvement_over_mixture: float
    hallucination_detected: bool = False
    explanation: str | None = None


SCORE_FIELDS = (
    'intelligibility',
    'noise_suppression',
    'speaker_preservation',
    'distortion',
    'content_fidelity',
    'overall_quality',
    'improvement_over_mixture',
)


def _extract_json(text):
    match = re.search(r'\{.*\}', text, flags=re.DOTALL)
    return match.group(0) if match else text


def _recover_truncated_payload(text):
    """Recover complete scalar fields when only an optional trailing string was truncated."""
    payload = {}
    for field in (*SCORE_FIELDS, 'av_synchronization'):
        match = re.search(
            rf'"{re.escape(field)}"\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+))',
            text,
        )
        if match:
            payload[field] = float(match.group(1))
    missing = [field for field in SCORE_FIELDS if field not in payload]
    if missing:
        raise ValueError(f'Truncated critic response missing recoverable fields: {missing}')
    hallucination = re.search(r'"hallucination_detected"\s*:\s*(true|false)', text, flags=re.IGNORECASE)
    payload['hallucination_detected'] = bool(hallucination and hallucination.group(1).lower() == 'true')
    payload['explanation'] = None
    return payload


def parse_critic_score_json(text, minimum=0.0, maximum=5.0):
    try:
        payload = json.loads(_extract_json(text))
    except json.JSONDecodeError:
        payload = _recover_truncated_payload(text)
    if 'score' in payload:
        scalar = float(payload['score'])
        payload = {
            **payload,
            'intelligibility': payload.get('intelligibility', scalar),
            'noise_suppression': payload.get('noise_suppression', scalar),
            'speaker_preservation': payload.get('speaker_preservation', scalar),
            'distortion': payload.get('distortion', scalar),
            'content_fidelity': payload.get('content_fidelity', scalar),
            'overall_quality': payload.get('overall_quality', scalar),
            'improvement_over_mixture': payload.get('improvement_over_mixture', 0.0),
            'hallucination_detected': payload.get('hallucination_detected', False),
        }
    missing = [field for field in SCORE_FIELDS if field not in payload]
    if missing:
        raise ValueError(f'Critic response missing fields: {missing}')
    score = CriticScore(
        intelligibility=float(payload['intelligibility']),
        noise_suppression=float(payload['noise_suppression']),
        speaker_preservation=float(payload['speaker_preservation']),
        distortion=float(payload['distortion']),
        content_fidelity=float(payload['content_fidelity']),
        av_synchronization=(
            None if payload.get('av_synchronization') is None else float(payload['av_synchronization'])
        ),
        overall_quality=float(payload['overall_quality']),
        improvement_over_mixture=float(payload['improvement_over_mixture']),
        hallucination_detected=bool(payload.get('hallucination_detected', False)),
        explanation=payload.get('explanation'),
    )
    for field in SCORE_FIELDS:
        value = getattr(score, field)
        if not minimum <= value <= maximum:
            raise ValueError(f'Critic score {field}={value} is outside [{minimum}, {maximum}]')
    if score.av_synchronization is not None and not minimum <= score.av_synchronization <= maximum:
        raise ValueError('Critic score av_synchronization is outside range')
    return score
