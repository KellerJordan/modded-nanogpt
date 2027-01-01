"""Offline provider for the one pinned FA3 artifact, verified by upstream on import."""
def get_kernel(repo, revision, trust_remote_code):
    assert repo == "devenpzak/flash-attn3-12864" and revision == "64c1e6d1f2780e7931839f41426ddcdb564a7cb9"
    import fa3_local
    return fa3_local
