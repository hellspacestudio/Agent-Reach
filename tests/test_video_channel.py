# -*- coding: utf-8 -*-
"""Offline tests for the ``video`` channel (watch any video)."""

import pytest

from agent_reach.channels import get_channel
from agent_reach.channels.video import DOWNLOAD_FAILED, VideoChannel, _classify_ytdlp, _target_url
from agent_reach.runtime.result import (
    BAD_INPUT,
    NEED_LOGIN,
    NOT_FOUND,
    PLATFORM_BLOCKED,
    ReachError,
)
from agent_reach.runtime.run import CommandFailed


def _failed(stderr):
    return CommandFailed("UPSTREAM_BROKEN", "yt-dlp exited 1: " + stderr, stderr=stderr)


def test_registered_and_never_claims_read_links():
    ch = get_channel("video")
    assert isinstance(ch, VideoChannel)
    assert [a.name for a in ch.actions] == ["watch"]
    for url in ["https://www.instagram.com/reel/x/", "https://youtu.be/abc", "https://example.com"]:
        assert ch.can_handle(url) is False


@pytest.mark.parametrize("stderr, code", [
    ("ERROR: Sign in to confirm you're not a bot", PLATFORM_BLOCKED),
    ("ERROR: Unable to download webpage: HTTP Error 429: Too Many Requests", PLATFORM_BLOCKED),
    ("ERROR: Video unavailable", NOT_FOUND),
    ("ERROR: This content is only available for logged-in users. Login required", NEED_LOGIN),
    ("ERROR: Unsupported URL: https://example.com", BAD_INPUT),
    ("ERROR: something odd", DOWNLOAD_FAILED),
])
def test_ytdlp_errors_map_to_codes(stderr, code):
    assert _classify_ytdlp(_failed(stderr)).code == code


def test_site_rate_limit_does_not_trigger_channel_cooldown():
    # RATE_LIMITED would pause every site for an hour; one site's limit must not.
    assert _classify_ytdlp(_failed("HTTP Error 429")).code != "RATE_LIMITED"


@pytest.mark.parametrize("target", ["http://127.0.0.1/x.mp4", "http://localhost/v", "file:///etc/passwd", ""])
def test_rejects_local_targets(target):
    with pytest.raises(ReachError) as exc:
        _target_url(target)
    assert exc.value.code == BAD_INPUT


def test_bare_host_gets_https():
    assert _target_url("www.instagram.com/reel/abc/") == "https://www.instagram.com/reel/abc/"


def test_validate_params():
    ch = VideoChannel()
    with pytest.raises(ReachError):
        ch.validate_params("watch", {"transcript": "maybe"})
    with pytest.raises(ReachError):
        ch.validate_params("watch", {"frames": 0})
    ch.validate_params("watch", {"transcript": "auto", "frames": 12})
