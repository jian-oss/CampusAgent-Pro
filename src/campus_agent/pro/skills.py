import json
from pathlib import Path

class Skills:
    def __init__(self, directory):
        self.directory = Path(directory)

    def select(self, agent, message):
        selected = []
        for path in sorted(self.directory.glob('*')):
            if path.suffix == '.json':
                data = json.loads(path.read_text(encoding='utf-8-sig'))
                agents, words, content = data['agents'], data.get('keywords', []), data['content']
            elif path.suffix == '.md':
                # Metadata on first line: <!-- {"agents": [...], "keywords": [...]} -->
                header, content = path.read_text(encoding='utf-8-sig').split('\n', 1)
                data = json.loads(header.removeprefix('<!--').removesuffix('-->').strip())
                agents, words = data['agents'], data.get('keywords', [])
            else:
                continue
            if (agent in agents or '*' in agents) and (not words or any(w in message for w in words)):
                selected.append({'name': path.name, 'content': content})
        return selected
