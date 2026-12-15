class Budget:
    """Test-only attempt boundary; runtime must inject the SQL-backed boundary."""

    def __init__(self):
        self.calls = 0

    async def invoke(self, kind, operation_key, request_hash, dispatch):
        self.calls += 1
        return await dispatch()
