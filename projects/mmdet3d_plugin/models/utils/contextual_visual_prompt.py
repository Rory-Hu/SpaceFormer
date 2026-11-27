"""Named exports for SpaceFormer's contextual visual prompt module."""

from .prompt import FFCM, FourierUnit, Freq_Fusion, PadPrompter

ContextualVisualPrompt = PadPrompter
ContextualPromptFusion = FFCM

__all__ = [
    'ContextualVisualPrompt', 'ContextualPromptFusion', 'FFCM',
    'FourierUnit', 'Freq_Fusion', 'PadPrompter'
]
