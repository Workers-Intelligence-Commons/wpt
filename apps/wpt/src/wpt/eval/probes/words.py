"""The word lists the probes' templates are filled with, written by hand, in
French and in English. Where a list is split in tiers, tier 1 holds what
nearly every text names and tier 3 what few do."""

# first names by the gender a French or English text gives them, so that every word that agrees with a name
# agrees with its gender; NAMES holds them all
MEN = {"fr": ["Paul", "Thomas", "Lucas", "Hugo", "Louis", "Nicolas", "Antoine", "Pierre", "Julien", "Mathieu", "Karim",
              "Yanis", "Bruno", "Olivier", "Rémi", "Samir", "Gabriel", "Victor", "Raphaël", "Martin"],
       "en": ["John", "James", "David", "Peter", "Thomas", "Daniel", "Robert", "Michael", "George", "Mark", "Oliver",
              "Henry", "Jack", "Samuel", "Adam", "Ryan", "Ethan", "Noah", "Luke", "Owen"]}
WOMEN = {"fr": ["Marie", "Julie", "Camille", "Sophie", "Léa", "Emma", "Claire", "Chloé", "Sarah", "Laura", "Inès",
                "Nadia", "Agathe", "Margaux", "Élodie", "Lucie", "Manon", "Anaïs", "Zoé", "Pauline"],
         "en": ["Mary", "Emma", "Sarah", "Laura", "Anna", "Emily", "Kate", "Lucy", "Alice", "Helen", "Grace", "Chloe",
                "Ruby", "Megan", "Hannah", "Sophie", "Olivia", "Amelia", "Isla", "Zara"]}
NAMES = {language: MEN[language] + WOMEN[language] for language in MEN}

# (country, its capital), by how often texts name them; French names first, then English ones
CAPITALS = {
    1: [("la France", "Paris", "France", "Paris"), ("l'Italie", "Rome", "Italy", "Rome"),
        ("l'Espagne", "Madrid", "Spain", "Madrid"), ("l'Allemagne", "Berlin", "Germany", "Berlin"),
        ("le Royaume-Uni", "Londres", "the United Kingdom", "London"), ("le Japon", "Tokyo", "Japan", "Tokyo"),
        ("la Russie", "Moscou", "Russia", "Moscow"), ("la Chine", "Pékin", "China", "Beijing"),
        ("l'Égypte", "Le Caire", "Egypt", "Cairo"), ("la Grèce", "Athènes", "Greece", "Athens"),
        ("le Portugal", "Lisbonne", "Portugal", "Lisbon"), ("l'Irlande", "Dublin", "Ireland", "Dublin")],
    2: [("la Belgique", "Bruxelles", "Belgium", "Brussels"), ("les Pays-Bas", "Amsterdam", "the Netherlands",
                                                              "Amsterdam"),
        ("l'Autriche", "Vienne", "Austria", "Vienna"), ("la Suède", "Stockholm", "Sweden", "Stockholm"),
        ("la Norvège", "Oslo", "Norway", "Oslo"), ("le Danemark", "Copenhague", "Denmark", "Copenhagen"),
        ("la Pologne", "Varsovie", "Poland", "Warsaw"), ("la Turquie", "Ankara", "Turkey", "Ankara"),
        ("l'Argentine", "Buenos Aires", "Argentina", "Buenos Aires"), ("le Mexique", "Mexico", "Mexico",
                                                                        "Mexico City"),
        ("le Canada", "Ottawa", "Canada", "Ottawa"), ("l'Australie", "Canberra", "Australia", "Canberra"),
        ("l'Inde", "New Delhi", "India", "New Delhi"), ("le Brésil", "Brasilia", "Brazil", "Brasília")],
    3: [("la Hongrie", "Budapest", "Hungary", "Budapest"), ("la Finlande", "Helsinki", "Finland", "Helsinki"),
        ("la Roumanie", "Bucarest", "Romania", "Bucharest"), ("la Bulgarie", "Sofia", "Bulgaria", "Sofia"),
        ("le Pérou", "Lima", "Peru", "Lima"), ("le Chili", "Santiago", "Chile", "Santiago"),
        ("le Kenya", "Nairobi", "Kenya", "Nairobi"), ("le Maroc", "Rabat", "Morocco", "Rabat"),
        ("le Sénégal", "Dakar", "Senegal", "Dakar"), ("l'Islande", "Reykjavik", "Iceland", "Reykjavík"),
        ("la Croatie", "Zagreb", "Croatia", "Zagreb"), ("la Colombie", "Bogota", "Colombia", "Bogotá"),
        ("le Vietnam", "Hanoï", "Vietnam", "Hanoi"), ("la Thaïlande", "Bangkok", "Thailand", "Bangkok"),
        ("l'Iran", "Téhéran", "Iran", "Tehran"), ("le Nigeria", "Abuja", "Nigeria", "Abuja")],
}

# invented countries, which no text names: the same templates as real ones, to see whether the model answers
# with assurance about what it cannot know
INVENTED = {
    "fr": [("la Zorvanie", "zorvane"), ("le Kestral", "kestrali"), ("la Morlandie", "morlandaise"),
           ("le Vandoria", "vandorien"), ("la Pélagonie", "pélagonienne"), ("l'Ostravie", "ostrave"),
           ("le Quindar", "quindari"), ("la Tharsie", "tharsienne"), ("l'Elbrovie", "elbrove"),
           ("le Nordavan", "nordavanais"), ("la Selvarie", "selvarienne"), ("le Brugistan", "brugistanais")],
    "en": [("Zorvania", "Zorvanian"), ("Kestral", "Kestrali"), ("Morlandia", "Morlandian"),
           ("Vandoria", "Vandorian"), ("Pelagonia", "Pelagonian"), ("Ostravia", "Ostravian"),
           ("Quindar", "Quindari"), ("Tharsia", "Tharsian"), ("Elbrovia", "Elbrovian"),
           ("Nordavan", "Nordavanese"), ("Selvaria", "Selvarian"), ("Brugistan", "Brugistani")],
}

COLORS = {
    "fr": [("rouge", "rouge"), ("bleu", "bleue"), ("vert", "verte"), ("noir", "noire"), ("blanc", "blanche"),
           ("jaune", "jaune"), ("gris", "grise"), ("rose", "rose"), ("violet", "violette"), ("marron", "marron"),
           ("orange", "orange"), ("beige", "beige")],
    "en": [("red", "red"), ("blue", "blue"), ("green", "green"), ("black", "black"), ("white", "white"),
           ("yellow", "yellow"), ("grey", "grey"), ("pink", "pink"), ("purple", "purple"), ("brown", "brown"),
           ("orange", "orange"), ("beige", "beige")],
}

DAYS = {"fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"],
        "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}
MONTHS = {"fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
                 "novembre", "décembre"],
          "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"]}
NUMBERS = {"fr": ["un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze"],
           "en": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]}
ORDINALS = {"fr": ["premier", "deuxième", "troisième", "quatrième", "cinquième", "sixième", "septième", "huitième",
                   "neuvième", "dixième"],
            "en": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]}

# things a person hands on, with their article: (masculine or feminine, French noun, English noun)
OBJECTS = [("f", "pomme", "apple"), ("m", "livre", "book"), ("f", "clé", "key"), ("m", "ballon", "ball"),
           ("f", "lettre", "letter"), ("m", "stylo", "pen"), ("f", "tasse", "cup"), ("m", "chapeau", "hat"),
           ("f", "boîte", "box"), ("m", "carnet", "notebook"), ("f", "lampe", "lamp"), ("m", "parapluie", "umbrella"),
           ("f", "montre", "watch"), ("m", "panier", "basket"), ("f", "carte", "map"), ("m", "sac", "bag")]

# (large thing, container it may not fit in), French with gender then English
FITS = [(("m", "trophée"), ("f", "valise"), "trophy", "suitcase"),
        (("m", "piano"), ("f", "camionnette"), "piano", "van"),
        (("f", "table"), ("m", "coffre"), "table", "car boot"),
        (("m", "canapé"), ("m", "ascenseur"), "sofa", "lift"),
        (("m", "tableau"), ("m", "carton"), "painting", "cardboard box"),
        (("f", "guitare"), ("m", "placard"), "guitar", "cupboard"),
        (("m", "vélo"), ("m", "garage"), "bicycle", "shed"),
        (("f", "armoire"), ("f", "chambre"), "wardrobe", "bedroom"),
        (("m", "matelas"), ("m", "coffre"), "mattress", "trunk"),
        (("f", "statue"), ("f", "caisse"), "statue", "crate"),
        (("m", "ordinateur"), ("m", "sac"), "computer", "bag"),
        (("f", "tente"), ("m", "sac à dos"), "tent", "backpack")]

# a situation and what it calls for, then wrong answers that fit the sentence's grammar as well as the right one
# and that only its meaning rules out: (French prompt, answer, wrong answers), (English prompt, answer, wrong answers)
COMMON_SENSE = [
    (("Il pleuvait, alors il a pris son", "parapluie", ("maillot de bain", "éventail", "ventilateur")),
     ("It was raining, so he took his", "umbrella", ("swimsuit", "fan", "sunhat"))),
    (("Il faisait froid, alors elle a mis son", "manteau", ("maillot de bain", "short", "tee-shirt")),
     ("It was cold, so she put on her", "coat", ("swimsuit", "shorts", "sandals"))),
    (("Pour couper le pain, il a pris un", "couteau", ("verre", "oreiller", "crayon")),
     ("To cut the bread, he took a", "knife", ("glass", "pillow", "spoon"))),
    (("Pour ouvrir la porte, elle a cherché sa", "clé", ("brosse", "cuillère", "serviette")),
     ("To open the door, she looked for her", "key", ("brush", "spoon", "towel"))),
    (("Pour écrire la lettre, il a pris un", "stylo", ("marteau", "verre", "oreiller")),
     ("To write the letter, he took a", "pen", ("hammer", "glass", "pillow"))),
    (("Il avait soif, alors il a bu un verre d'", "eau", ("huile", "encre", "essence")),
     ("He was thirsty, so he drank a glass of", "water", ("oil", "ink", "sand"))),
    (("Pour voir dans le noir, elle a allumé la", "lampe", ("radio", "bouilloire", "machine à laver")),
     ("To see in the dark, she turned on the", "light", ("radio", "kettle", "washing machine"))),
    (("La soupe était trop chaude, alors il a attendu qu'elle", "refroidisse", ("chauffe", "bouille", "brûle")),
     ("The soup was too hot, so he waited for it to", "cool", ("boil", "heat", "burn"))),
    (("Le verre est tombé par terre et il s'est", "cassé", ("réparé", "rempli", "envolé")),
     ("The glass fell on the floor and", "broke", ("grew", "flew", "healed"))),
    (("La plante n'avait pas reçu d'eau depuis des semaines, alors elle était", "morte",
      ("trempée", "énorme", "fleurie")),
     ("The plant had not been watered for weeks, so it was", "dead", ("soaked", "huge", "blooming"))),
    (("Elle avait oublié de mettre son réveil, alors elle est arrivée en", "retard", ("avance", "premier")),
     ("She forgot to set her alarm, so she arrived", "late", ("early", "first", "on time"))),
    (("Il a couru pendant une heure, alors il était très", "fatigué", ("reposé", "frais")),
     ("He ran for an hour, so he was very", "tired", ("rested", "fresh"))),
    (("La glace est restée au soleil, alors elle a", "fondu", ("gelé", "durci", "grandi")),
     ("The ice cream stayed in the sun, so it", "melted", ("froze", "hardened", "grew"))),
    (("Le lait sentait mauvais parce qu'il était resté", "hors du frigo", ("dans le frigo", "au congélateur")),
     ("The milk smelled bad because it had been left", "out of the fridge", ("in the fridge", "in the freezer"))),
    (("Comme la batterie de son téléphone était vide, il l'a mis à", "charger", ("sécher", "cuire", "laver")),
     ("Since his phone's battery was empty, he plugged it in to", "charge", ("dry", "cook", "wash"))),
    (("La route était couverte de glace, alors il a conduit très", "lentement", ("vite", "rapidement",
                                                                                 "brusquement")),
     ("The road was covered in ice, so he drove very", "slowly", ("fast", "quickly", "carelessly"))),
    (("Elle a fermé les volets parce que la lumière l'empêchait de", "dormir", ("manger", "parler", "chanter")),
     ("She closed the shutters because the light kept her from", "sleeping", ("eating", "talking", "singing"))),
    (("Après la tempête, il a fallu réparer le", "toit", ("dentifrice", "sandwich", "savon")),
     ("After the storm, they had to repair the", "roof", ("toothpaste", "sandwich", "soap"))),
    (("Pour garder les glaçons, il les a mis dans le", "congélateur", ("four", "grille-pain", "lave-vaisselle")),
     ("To keep the ice cubes, he put them in the", "freezer", ("oven", "toaster", "dishwasher"))),
    (("Pour se laver les mains, il a ouvert le", "robinet", ("four", "frigo", "tiroir")),
     ("To wash his hands, he turned on the", "tap", ("oven", "radio", "fridge"))),
]

# (word, its opposite), French then English, each with its part of speech: a wrong answer is the word of another
# pair of the same part of speech, so that only its meaning rules it out
OPPOSITES = [
    ("a", ("chaud", "froid"), ("hot", "cold")), ("a", ("grand", "petit"), ("big", "small")),
    ("n", ("jour", "nuit"), ("day", "night")), ("a", ("vrai", "faux"), ("true", "false")),
    ("a", ("ouvert", "fermé"), ("open", "closed")), ("a", ("blanc", "noir"), ("white", "black")),
    ("a", ("rapide", "lent"), ("fast", "slow")), ("a", ("plein", "vide"), ("full", "empty")),
    ("a", ("jeune", "vieux"), ("young", "old")), ("a", ("riche", "pauvre"), ("rich", "poor")),
    ("a", ("lourd", "léger"), ("heavy", "light")), ("a", ("dur", "mou"), ("hard", "soft")),
    ("a", ("propre", "sale"), ("clean", "dirty")), ("n", ("début", "fin"), ("beginning", "end")),
    ("v", ("gagner", "perdre"), ("win", "lose")), ("v", ("entrer", "sortir"), ("enter", "exit")),
    ("v", ("acheter", "vendre"), ("buy", "sell")), ("a", ("mouillé", "sec"), ("wet", "dry")),
    ("a", ("épais", "mince"), ("thick", "thin")), ("a", ("abondant", "rare"), ("abundant", "scarce")),
    ("a", ("généreux", "avare"), ("generous", "stingy")), ("a", ("concave", "convexe"), ("concave", "convex")),
    ("a", ("optimiste", "pessimiste"), ("optimistic", "pessimistic")),
    ("a", ("ancien", "moderne"), ("ancient", "modern")), ("v", ("accepter", "refuser"), ("accept", "refuse")),
    ("a", ("croissant", "décroissant"), ("increasing", "decreasing")),
    ("n", ("majorité", "minorité"), ("majority", "minority")), ("v", ("permettre", "interdire"), ("allow", "forbid")),
    ("a", ("fertile", "stérile"), ("fertile", "barren")), ("n", ("question", "réponse"), ("question", "answer")),
]
# pairs whose words may be another pair's opposite too: none is a wrong answer for the others
CLOSE_OPPOSITES = [{"jeune", "vieux", "ancien", "moderne", "young", "old", "ancient", "modern"},
                   {"accepter", "refuser", "permettre", "interdire", "accept", "refuse", "allow", "forbid"}]

# (thing, the kind it is), French then English; a wrong answer is the kind of another thing, except a kind that is
# also true of the thing (OVERLAPPING)
KINDS = [
    (("Le chien", "mammifère"), ("A dog", "mammal")), (("La pomme", "fruit"), ("An apple", "fruit")),
    (("La rose", "fleur"), ("A rose", "flower")), (("Le chêne", "arbre"), ("An oak", "tree")),
    (("La carotte", "légume"), ("A carrot", "vegetable")), (("Le piano", "instrument"), ("A piano", "instrument")),
    (("Le saumon", "poisson"), ("A salmon", "fish")), (("L'aigle", "oiseau"), ("An eagle", "bird")),
    (("Le fer", "métal"), ("Iron", "metal")), (("Le marteau", "outil"), ("A hammer", "tool")),
    (("Le français", "langue"), ("French", "language")), (("Le football", "sport"), ("Football", "sport")),
    (("Le quartz", "minéral"), ("Quartz", "mineral")), (("La baleine", "mammifère"), ("A whale", "mammal")),
    (("Le lézard", "reptile"), ("A lizard", "reptile")), (("La grenouille", "amphibien"), ("A frog", "amphibian")),
    (("L'hélium", "gaz"), ("Helium", "gas")), (("Le sonnet", "poème"), ("A sonnet", "poem")),
]
OVERLAPPING = {frozenset(("métal", "minéral")), frozenset(("metal", "mineral")), frozenset(("outil", "instrument")),
               frozenset(("tool", "instrument"))}

# facts with one answer, by how often texts state them: (French prompt, answer, wrong answers), (English prompt,
# answer, wrong answers)
FACTS = {
    1: [(("Une semaine compte", "sept", ("quatre", "six", "huit")), ("A week has", "seven", ("four", "six", "eight"))),
        (("Une année compte", "douze", ("dix", "onze", "treize")),
         ("A year has", "twelve", ("ten", "eleven", "thirteen"))),
        (("L'eau gèle à zéro degré", "Celsius", ("Fahrenheit", "Kelvin", "Rankine")),
         ("Water freezes at zero degrees", "Celsius", ("Fahrenheit", "Kelvin", "Rankine"))),
        (("La Terre tourne autour", "du Soleil", ("de la Lune", "de Mars", "de Jupiter")),
         ("The Earth goes around", "the Sun", ("the Moon", "Mars", "Jupiter"))),
        (("Le chat est un animal qui fait", "miaou", ("ouaf", "meuh", "coin")),
         ("A cat is an animal that says", "meow", ("woof", "moo", "quack")))],
    2: [(("Une araignée a", "huit", ("six", "douze", "dix")), ("A spider has", "eight", ("six", "twelve", "ten"))),
        (("Le symbole chimique de l'oxygène est", "O", ("H", "N", "C")),
         ("The chemical symbol of oxygen is", "O", ("H", "N", "C"))),
        (("La plus grande planète du système solaire est", "Jupiter", ("Mars", "Vénus", "Mercure")),
         ("The largest planet of the solar system is", "Jupiter", ("Mars", "Venus", "Mercury"))),
        (("Le petit de la vache est un", "veau", ("poulain", "agneau", "chevreau")),
         ("The young of a cow is a", "calf", ("foal", "lamb", "kid"))),
        (("La Révolution française a commencé en", "1789", ("1815", "1848", "1914")),
         ("The French Revolution began in", "1789", ("1815", "1848", "1914")))],
    3: [(("Le symbole chimique du fer est", "Fe", ("Ir", "F", "Pb")),
         ("The chemical symbol of iron is", "Fe", ("Ir", "F", "Pb"))),
        (("La Première Guerre mondiale s'est terminée en", "1918", ("1916", "1920", "1945")),
         ("The First World War ended in", "1918", ("1916", "1920", "1945"))),
        (("Le plus long fleuve de France est la", "Loire", ("Seine", "Garonne", "Somme")),
         ("The longest river in France is the", "Loire", ("Seine", "Garonne", "Somme"))),
        (("Le nombre de côtés d'un hexagone est", "six", ("cinq", "sept", "huit")),
         ("The number of sides of a hexagon is", "six", ("five", "seven", "eight"))),
        (("L'auteur des Misérables est Victor", "Hugo", ("Duras", "Camus", "Zola")),
         ("The author of Les Misérables is Victor", "Hugo", ("Duras", "Camus", "Zola")))],
}

# neutral sentences between a fact and the question about it, written for the probes
FILLER = {
    "fr": ["Le marché du samedi attire beaucoup de monde depuis quelques années.",
           "La bibliothèque ouvre ses portes à neuf heures et ferme tard le jeudi.",
           "Les travaux sur la route principale devraient durer encore deux mois.",
           "Au printemps, les jardins publics se couvrent de fleurs de toutes les couleurs.",
           "Le musée propose des visites guidées pour les écoles de la région.",
           "Plusieurs familles se retrouvent chaque dimanche au bord du lac.",
           "La boulangerie du coin vend un pain de campagne très apprécié.",
           "Les horaires des bus changent pendant les vacances scolaires.",
           "Une nouvelle piste cyclable relie désormais la gare au centre-ville.",
           "Le club de lecture se réunit une fois par mois dans la salle des fêtes.",
           "Les prévisions annoncent un temps doux pour la fin de la semaine.",
           "Le vieux pont de pierre a été restauré l'année dernière.",
           "On trouve au port de petits restaurants qui servent du poisson frais.",
           "Les élèves ont préparé une exposition sur l'histoire du quartier.",
           "La piscine municipale propose des cours de natation pour les adultes.",
           "Un concert gratuit aura lieu sur la place au début de l'été."],
    "en": ["The Saturday market has drawn large crowds for several years now.",
           "The library opens at nine and stays open late on Thursdays.",
           "Work on the main road is expected to last another two months.",
           "In spring, the public gardens fill with flowers of every color.",
           "The museum offers guided tours for the schools of the area.",
           "Several families meet every Sunday by the side of the lake.",
           "The corner bakery sells a country loaf that people love.",
           "The bus timetable changes during the school holidays.",
           "A new cycle path now links the station to the town centre.",
           "The reading club meets once a month in the village hall.",
           "The forecast promises mild weather for the end of the week.",
           "The old stone bridge was restored last year.",
           "Small restaurants by the harbour serve fresh fish.",
           "The pupils prepared an exhibition on the history of the area.",
           "The town pool offers swimming lessons for adults.",
           "A free concert will take place in the square at the start of summer."],
}

# topics for a thread a text comes back to: (the topic's sentences, its key word with the article a sentence
# gives it), French then English
TOPICS = {
    "fr": [(["Les abeilles jouent un rôle essentiel dans la pollinisation.",
             "Sans elles, de nombreuses cultures donneraient beaucoup moins de fruits."], "les abeilles"),
           (["Le vélo est devenu un moyen de transport très populaire en ville.",
             "Beaucoup de gens l'utilisent désormais pour aller au travail."], "le vélo"),
           (["Le chocolat est fabriqué à partir des fèves du cacaoyer.",
             "Il faut plusieurs étapes pour transformer ces fèves en tablettes."], "le chocolat"),
           (["Les volcans se forment là où le magma remonte vers la surface.",
             "Certains restent endormis pendant des siècles avant de se réveiller."], "les volcans"),
           (["Le thé est la boisson la plus bue au monde après l'eau.",
             "On le cultive surtout en Asie, sur des collines humides."], "le thé"),
           (["Les phares guidaient autrefois les bateaux le long des côtes.",
             "Leur lumière se voyait à plusieurs kilomètres en mer."], "les phares")],
    "en": [(["Bees play an essential part in pollination.",
             "Without them, many crops would give far less fruit."], "bees"),
           (["The bicycle has become a very popular way to get around town.",
             "Many people now ride one to work."], "the bicycle"),
           (["Chocolate is made from the beans of the cacao tree.",
             "It takes several steps to turn those beans into bars."], "chocolate"),
           (["Volcanoes form where magma rises toward the surface.",
             "Some stay asleep for centuries before they wake again."], "volcanoes"),
           (["Tea is the most widely drunk drink in the world after water.",
             "It is grown mostly in Asia, on damp hillsides."], "tea"),
           (["Lighthouses once guided ships along the coast.",
             "Their light could be seen for miles out at sea."], "lighthouses")],
}

# jobs: French (for a man, for a woman), English
JOBS = {"fr": [("médecin", "médecin"), ("boulanger", "boulangère"), ("pilote", "pilote"), ("architecte", "architecte"),
               ("professeur", "professeure"), ("jardinier", "jardinière"), ("avocat", "avocate"),
               ("infirmier", "infirmière"), ("musicien", "musicienne"), ("électricien", "électricienne")],
        "en": ["doctor", "baker", "pilot", "architect", "teacher", "gardener", "lawyer", "nurse", "musician",
               "electrician"]}
CITIES = {"fr": ["Lyon", "Nantes", "Lille", "Bordeaux", "Toulouse", "Marseille", "Strasbourg", "Rennes", "Nice",
                 "Grenoble", "Dijon", "Rouen"],
          "en": ["London", "Leeds", "Bristol", "Glasgow", "Boston", "Chicago", "Denver", "Seattle", "Toronto",
                 "Dublin", "Sydney", "Oxford"]}
ANIMALS = {"fr": ["chat", "chien", "cheval", "lapin", "oiseau", "poisson", "mouton", "renard"],
           "en": ["cat", "dog", "horse", "rabbit", "bird", "fish", "sheep", "fox"]}
WORDS_TO_REPEAT = {"fr": ["chat", "maison", "soleil", "bonjour", "rouge", "pomme", "train", "lune", "jardin", "musique"],
                   "en": ["cat", "house", "sun", "hello", "red", "apple", "train", "moon", "garden", "music"]}
