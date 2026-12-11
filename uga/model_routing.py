"""Bounded primary/fallback routing for side-effect-free model decisions.

A route's ``protocol`` names the wire format it can parse, never the identity
of the serving model. Pairing is refused across wire formats, and receipts keep
both configured model names so a fallback that merely emits Lumine2-shaped text
is reported as that endpoint, not as a real Lumine2 service.
"""
from __future__ import annotations

import math
from time import monotonic

from .model_adapter import ModelAdapterError, ModelUnavailableError, ToolCall


def bounded_request_timeout(cap_seconds: float, remaining_seconds: float) -> float:
    """Cap a single model request by route policy and a shared monotonic deadline."""
    for value in (cap_seconds, remaining_seconds):
        if (type(value) not in (int, float) or not 0 < value <= 3600 or
                value != value):
            raise ValueError("model request budgets must be finite positive seconds")
    timeout = min(float(cap_seconds), float(remaining_seconds), 60.0)
    if timeout < 0.1:
        raise TimeoutError("model decision deadline is exhausted")
    return timeout


def movement_model_timeout(remaining_seconds: float) -> float:
    """Bound each delegated high-frequency movement inference to 15 seconds."""
    return bounded_request_timeout(15.0, remaining_seconds)


class ModelRouteError(ModelAdapterError):
    """No configured route completed a decision within the bounded deadline."""


class PrimaryFallbackAdapter:
    """Fail over only on transport/429/5xx unavailability, never on bad decisions."""
    def __init__(self, primary, fallback, *, primary_timeout_s: float = 18.0):
        if primary.protocol != fallback.protocol:
            raise ValueError("primary and fallback protocols must match")
        if primary.wire_format != fallback.wire_format:
            raise ValueError("primary and fallback wire formats must match")
        if (type(primary_timeout_s) not in (int, float) or
                not 0.1 <= primary_timeout_s <= 60.0):
            raise ValueError("primary route timeout must be in [0.1, 60] seconds")
        self.primary = primary
        self.fallback = fallback
        self.accepts_visual_context = bool(
            getattr(primary, "accepts_visual_context", False) or
            getattr(fallback, "accepts_visual_context", False))
        self.accepts_extended_vision = bool(
            getattr(primary, "accepts_extended_vision", False) or
            getattr(fallback, "accepts_extended_vision", False))
        self.model = primary.model
        self.protocol = primary.protocol
        self.wire_format = primary.wire_format
        self.endpoint = primary.endpoint
        self.timeout_s = primary.timeout_s
        self.primary_timeout_s = min(float(primary_timeout_s), primary.timeout_s)
        self.last_route = "primary"
        self.fallback_attempts = 0
        self.fallback_calls = 0
        self.primary_model = primary.model
        self.fallback_model = fallback.model

    def route_receipt(self) -> dict:
        """Honest route attribution for reports; no model identity is implied."""
        return {
            "protocol": self.protocol,
            "wire_format": self.wire_format,
            "last_route": self.last_route,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "fallback_attempts": self.fallback_attempts,
            "fallback_calls": self.fallback_calls,
        }

    def choose(self, goal, frame, *, history=None, timeout_s=None, previous_frame=None,
               screen_state=None, zoom_views=None, origin_frame=None,
               planning_step=False):
        if timeout_s is None:
            budget = self.timeout_s
        elif (type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or
              timeout_s < 0.1):
            raise ModelRouteError("decision deadline is exhausted")
        else:
            budget = min(self.timeout_s, float(timeout_s))
        try:
            budget = bounded_request_timeout(self.timeout_s, budget)
        except (ValueError, TimeoutError):
            raise ModelRouteError("decision deadline is exhausted") from None
        started = monotonic()
        deadline_at = started + budget
        self.last_route = "primary"
        try:
            primary_kwargs = {
                "history": history,
                "timeout_s": min(budget, self.primary_timeout_s),
                "deadline_at": deadline_at,
            }
            if getattr(self.primary, "accepts_visual_context", False):
                primary_kwargs.update(previous_frame=previous_frame, screen_state=screen_state)
            if getattr(self.primary, "accepts_extended_vision", False):
                primary_kwargs.update(zoom_views=zoom_views, origin_frame=origin_frame,
                                     planning_step=planning_step)
            call = self.primary.choose(goal, frame, **primary_kwargs)
            self.last_route = "primary"
            return call
        except ModelUnavailableError:
            remaining = deadline_at - monotonic()
            self.last_route = "fallback"
            self.fallback_attempts += 1
            if remaining < 0.1:
                raise ModelRouteError("primary route exhausted the decision deadline") from None
            try:
                fallback_kwargs = {
                    "history": history,
                    "timeout_s": min(remaining, self.fallback.timeout_s),
                    "deadline_at": deadline_at,
                }
                if getattr(self.fallback, "accepts_visual_context", False):
                    fallback_kwargs.update(previous_frame=previous_frame,
                                           screen_state=screen_state)
                if getattr(self.fallback, "accepts_extended_vision", False):
                    fallback_kwargs.update(zoom_views=zoom_views, origin_frame=origin_frame,
                                          planning_step=planning_step)
                call = self.fallback.choose(goal, frame, **fallback_kwargs)
            except ModelUnavailableError:
                raise ModelRouteError("primary and fallback transports are unavailable") from None
            if type(call) is not ToolCall:
                raise ModelAdapterError("fallback route returned an invalid decision type")
            self.fallback_calls += 1
            return ToolCall(call.name, call.arguments, call.call_id,
                            source="fallback:" + call.source)
