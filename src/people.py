import json

import config


def load_people():
    # {name: course}
    if not config.PEOPLE_FILE.exists():
        return {}
    return json.loads(config.PEOPLE_FILE.read_text())


def save_people(people):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.PEOPLE_FILE.write_text(json.dumps(people, indent=2))


def add_person(name, course):
    people = load_people()
    people[name] = course
    save_people(people)
