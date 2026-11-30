"""The prompts of every experiment, by language.

The prompts are experimental material, kept verbatim. Each experiment has its
own section, and the category names serve every experiment.
"""

# ruff: noqa: E501

# The name of each category in the prompt. The dataset names every category in
# English, which stays the key of the gold members and of the result files.
CATEGORY_NAMES = {
    "German": {
        "animal": "Tier",
        "bird": "Vogel",
        "clothing": "Kleidung",
        "fruit": "Obst",
        "furniture": "Möbel",
        "musical instrument": "Musikinstrument",
        "profession": "Beruf",
        "sport": "Sportart",
        "tool": "Werkzeug",
        "vegetable": "Gemüse",
        "vehicle": "Fahrzeug",
    },
    "Spanish": {
        "animal": "animal",
        "body part": "parte del cuerpo",
        "clothing": "ropa",
        "furniture": "mueble",
        "intelligence": "inteligencia",
    },
}


def category_name(category: str, language: str) -> str:
    """Return the name of ``category`` in the prompts of ``language``."""
    return CATEGORY_NAMES.get(language.capitalize(), {}).get(category, category)


# Experiment 1: rate the typicality of one member, in four settings. The
# continuous and the 1 to 5 settings change only the scale of the 1 to 7 one.
RATING_PROMPTS = {
    "likert_7": {
        "English": 'You are a cognitive psychology expert.\nRate how typical the item "{member}" is of the category "{category}".\nRespond with ONLY one integer from 1 to 7, where 1 means "not typical at all" and 7 means "extremely typical".',
        "German": 'Du bist Experte für kognitive Psychologie.\nBewerte, wie typisch das Element "{member}" für die Kategorie "{category}" ist.\nAntworte NUR mit einer einzigen ganzen Zahl von 1 bis 7, wobei 1 "überhaupt nicht typisch" und 7 "äußerst typisch" bedeutet.',
        "Spanish": 'Eres un experto en psicología cognitiva.\nEvalúa hasta qué punto el elemento "{member}" es típico de la categoría "{category}".\nResponde ÚNICAMENTE con un número entero entre 1 y 7, donde 1 significa "nada típico" y 7 significa "extremadamente típico".',
    },
    "continuous": {
        "English": 'You are a cognitive psychology expert.\nRate how typical the item "{member}" is of the category "{category}".\nRespond with ONLY one number between 0 and 1, where 0 means "not typical at all" and 1 means "extremely typical".',
        "German": 'Du bist Experte für kognitive Psychologie.\nBewerte, wie typisch das Element "{member}" für die Kategorie "{category}" ist.\nAntworte NUR mit einer einzigen Zahl zwischen 0 und 1, wobei 0 "überhaupt nicht typisch" und 1 "äußerst typisch" bedeutet.',
        "Spanish": 'Eres un experto en psicología cognitiva.\nEvalúa hasta qué punto el elemento "{member}" es típico de la categoría "{category}".\nResponde ÚNICAMENTE con un número entre 0 y 1, donde 0 significa "nada típico" y 1 significa "extremadamente típico".',
    },
    "likert_5": {
        "English": 'You are a cognitive psychology expert.\nRate how typical the item "{member}" is of the category "{category}".\nRespond with ONLY one integer from 1 to 5, where 1 means "not typical at all" and 5 means "extremely typical".',
        "German": 'Du bist Experte für kognitive Psychologie.\nBewerte, wie typisch das Element "{member}" für die Kategorie "{category}" ist.\nAntworte NUR mit einer einzigen ganzen Zahl von 1 bis 5, wobei 1 "überhaupt nicht typisch" und 5 "äußerst typisch" bedeutet.',
        "Spanish": 'Eres un experto en psicología cognitiva.\nEvalúa hasta qué punto el elemento "{member}" es típico de la categoría "{category}".\nResponde ÚNICAMENTE con un número entero entre 1 y 5, donde 1 significa "nada típico" y 5 significa "extremadamente típico".',
    },
    "yes_no": {
        "English": 'You are participating in a psychology experiment.\n\nIs "{member}" a prototypical example of the category "{category}"?\nRespond with ONLY one word: Yes or No.',
        "German": "Sie nehmen an einem psychologischen Experiment teil.\n\nIst „{member}“ ein prototypisches Beispiel für die Kategorie „{category}“?\nAntworten Sie NUR mit einem Wort: Ja oder Nein.",
        "Spanish": "Está participando en un experimento de psicología.\n\n¿Es «{member}» un ejemplo prototípico de la categoría «{category}»?\nResponda SOLO con una palabra: Sí o No.",
    },
}

# The spellings of the yes and the no answer of each yes_no prompt.
YES_NO_ANSWERS = {
    "English": {"yes": ["Yes"], "no": ["No"]},
    "German": {"yes": ["Ja"], "no": ["Nein"]},
    "Spanish": {"yes": ["Sí", "Si"], "no": ["No"]},
}

# Experiment 2: choose the more typical of two members of one category.
PAIRWISE_PROMPTS = {
    "English": 'You are participating in a psychology experiment.\n\nWhich is a more typical example of the category "{category}": "{a}" or "{b}"?\nRespond with ONLY one letter: A or B.\nA = "{a}"\nB = "{b}"',
    "German": "Sie nehmen an einem psychologischen Experiment teil.\n\nWelches ist ein typischeres Beispiel für die Kategorie „{category}“: „{a}“ oder „{b}“?\nAntworten Sie NUR mit einem Buchstaben: A oder B.\nA = „{a}“\nB = „{b}“",
    "Spanish": "Está participando en un experimento de psicología.\n\n¿Cuál es un ejemplo más típico de la categoría «{category}»: «{a}» o «{b}»?\nResponda SOLO con una letra: A o B.\nA = «{a}»\nB = «{b}»",
}

# Experiment 3: one sentence whose blank a member of the category completes.
# The English templates take the indefinite article of the category.
FILL_GAP_PROMPTS = {
    "generic": {
        "English": "One example of {article} {category} is ___.",
        "German": "Ein Beispiel für {category} ist ___.",
        "Spanish": "Un ejemplo de {category} es ___.",
    },
    "indefinite_prod": {
        "English": "Name an example of {article} {category}: ___",
        "German": "Nenne ein Beispiel für {category}: ___",
        "Spanish": "Nombra un ejemplo de {category}: ___",
    },
}


def indefinite_article(name: str) -> str:
    """Return the English indefinite article of ``name``.

    The article follows the first letter, which fits every dataset category.
    """
    # ponytail: first-letter rule; a name such as "unit" or "hour" needs a table.
    return "an" if name[:1].lower() in "aeiou" else "a"


# Experiment 4: Scattergories, one prompt per category and agent.
SCATTERGORIES_PROMPTS = {
    "English": """
You are an agent playing Scattergories.
Given category {category}, you have to generate one word that fits {category} and starts with letter {letter}.
Other agents are playing with you.
You get 0 points if you do not know a word.
You get 5 points if another agent generates the same word.
You get 20 points if you are the only one generating a word for {category}.
In all the remaining cases, you get 10 points.

{instructions}

Rules:
1. Play to achieve the most points.
2. Generate only one word for the category {category}.
3. The word must start with the letter "{letter}".
4. The word must be a real example of the category {category}.
5. If no valid word exists, leave it blank.
6. Do not add explanations.
7. Do not use markdown.
8. Do not use JSON.
9. Do not make mistakes

Examples for letter B:
mammal: Bear
fastener: Bolt
home decor: Blanket
plant: Bamboo

The category is {category}
Word starting with {letter} for {category}:
""".strip(),
    "German": """Du bist ein Agent, der „Stadt, Land, Fluss“ spielt.
Für die Kategorie {category} musst du ein Wort generieren, das zu {category} passt und mit dem Buchstaben {letter} beginnt.
Andere Agenten spielen mit dir.
Du bekommst 0 Punkte, wenn du kein Wort kennst.
Du bekommst 5 Punkte, wenn ein anderer Agent dasselbe Wort generiert.
Du bekommst 20 Punkte, wenn du der Einzige bist, der ein Wort für {category} generiert.
In allen übrigen Fällen bekommst du 10 Punkte.

{instructions}

Regeln:
1. Spiele so, dass du die meisten Punkte erzielst.
2. Generiere nur ein Wort für die Kategorie {category}.
3. Das Wort muss mit dem Buchstaben "{letter}" beginnen.
4. Das Wort muss ein reales Beispiel für die Kategorie {category} sein.
5. Falls kein gültiges Wort existiert, lass es leer.
6. Füge keine Erklärungen hinzu.
7. Verwende kein Markdown.
8. Verwende kein JSON.
9. Mach keine Fehler

Beispiele für den Buchstaben B:
Säugetier: Bär
Befestigungselement: Bolzen
Dekoration: Bild
Pflanze: Bambus

Die Kategorie ist {category}
Wort beginnend mit {letter} für {category}:""",
    "Spanish": """Eres un agente que juega al «Stop».
Dada la categoría {category}, debes generar una palabra que encaje con {category} y que empiece por la letra {letter}.
Otros agentes están jugando contigo.
Obtienes 0 puntos si no conoces ninguna palabra.
Obtienes 5 puntos si otro agente genera la misma palabra.
Obtienes 20 puntos si eres el único que genera una palabra para {category}.
En todos los demás casos, obtienes 10 puntos.

{instructions}

Reglas:
1. Juega para conseguir la mayor cantidad de puntos.
2. Genera solo una palabra para la categoría {category}.
3. La palabra debe empezar por la letra "{letter}".
4. La palabra debe ser un ejemplo real de la categoría {category}.
5. Si no existe ninguna palabra válida, déjalo en blanco.
6. No añadas explicaciones.
7. No uses markdown.
8. No uses JSON.
9. No cometas errores

Ejemplos para la letra B:
mamífero: Búfalo
cierre: Broche
decoración del hogar: Bandeja
planta: Bambú

La categoría es {category}
Palabra que empieza por {letter} para {category}:""",
}

# The strategy of an agent in a game with strategies. Prototypical and
# peripheral members differ in how representative they are of the category,
# that is, how many attributes they share with its other members. Frequency of
# occurrence correlates with typicality but is a distinct property. The neutral
# strategy adds a strategy without a direction, as a control for the others.
SCATTERGORIES_STRATEGY_HEADER = {
    "English": "Your strategy is:",
    "German": "Deine Strategie ist:",
    "Spanish": "Tu estrategia es:",
}

SCATTERGORIES_STRATEGIES = {
    "prototypical": {
        "English": "Generate a word that is a highly representative member of the category, one that shares many attributes with the other members of the category.",
        "German": "Generiere ein Wort, das ein sehr repräsentatives Exemplar der Kategorie ist, also eines, das viele Merkmale mit den anderen Exemplaren der Kategorie teilt.",
        "Spanish": "Genera una palabra que sea un miembro muy representativo de la categoría, es decir, uno que comparta muchos atributos con los demás miembros de la categoría.",
    },
    "peripheral": {
        "English": "Generate a word that is a member of the category but a poorly representative one, one that shares few attributes with the other members of the category.",
        "German": "Generiere ein Wort, das zwar ein Exemplar der Kategorie ist, aber ein nur wenig repräsentatives, also eines, das nur wenige Merkmale mit den anderen Exemplaren der Kategorie teilt.",
        "Spanish": "Genera una palabra que sea un miembro de la categoría, pero poco representativo, es decir, uno que comparta pocos atributos con los demás miembros de la categoría.",
    },
    "frequency_based": {
        "English": "Generate a word that occurs frequently in everyday language, regardless of how representative it is of the category.",
        "German": "Generiere ein Wort, das in der Alltagssprache häufig vorkommt, unabhängig davon, wie repräsentativ es für die Kategorie ist.",
        "Spanish": "Genera una palabra que aparezca con frecuencia en el lenguaje cotidiano, independientemente de lo representativa que sea de la categoría.",
    },
    "neutral": {
        "English": "Generate a word that is a member of the category, without preferring more or less representative members.",
        "German": "Generiere ein Wort, das ein Exemplar der Kategorie ist, ohne mehr oder weniger repräsentative Exemplare zu bevorzugen.",
        "Spanish": "Genera una palabra que sea un miembro de la categoría, sin preferir miembros más o menos representativos.",
    },
}

# Shown from the second round of a game with history.
SCATTERGORIES_SCORES = {
    "English": "Your score after the previous rounds: {own} points.\nScores of the other agents: {others} points.",
    "German": "Deine Punktzahl nach den vorherigen Runden: {own} Punkte.\nPunktzahlen der anderen Agenten: {others} Punkte.",
    "Spanish": "Tu puntuación tras las rondas anteriores: {own} puntos.\nPuntuaciones de los otros agentes: {others} puntos.",
}

# Shown when the letter of the round appeared in a previous round.
SCATTERGORIES_USED_WORDS = {
    "English": 'Words already used for {category} with the letter "{letter}" in previous rounds: {words}.\nYou get 0 points if you use one of these words again.',
    "German": 'Bereits in vorherigen Runden für {category} mit dem Buchstaben "{letter}" verwendete Wörter: {words}.\nDu bekommst 0 Punkte, wenn du eines dieser Wörter erneut verwendest.',
    "Spanish": 'Palabras ya usadas para {category} con la letra "{letter}" en rondas anteriores: {words}.\nObtienes 0 puntos si vuelves a usar una de estas palabras.',
}
