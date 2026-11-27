"""Start the current API; original CLI engine remains under campus_agent.core."""
if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app:app', host='127.0.0.1', port=8000)
