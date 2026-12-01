"""The word lists the probes' templates are filled with, written by hand, in
French and in English. Where a list has levels, level 1 holds what nearly
every text names and level 3 what few do."""

NAMES = {
    "fr": ["Marie", "Paul", "Julie", "Thomas", "Camille", "Lucas", "Sophie", "Hugo", "Léa", "Louis", "Emma",
           "Nicolas", "Claire", "Antoine", "Chloé", "Pierre", "Sarah", "Julien", "Laura", "Mathieu", "Karim", "Inès",
           "Yanis", "Nadia", "Bruno", "Agathe", "Olivier", "Margaux", "Rémi", "Élodie", "Samir", "Lucie", "Gabriel",
           "Manon", "Victor", "Anaïs", "Raphaël", "Zoé", "Martin", "Pauline"],
    "en": ["Mary", "John", "Emma", "James", "Sarah", "David", "Laura", "Peter", "Anna", "Thomas", "Emily",
           "Daniel", "Kate", "Robert", "Lucy", "Michael", "Alice", "George", "Helen", "Mark", "Oliver", "Grace",
           "Henry", "Chloe", "Jack", "Ruby", "Samuel", "Megan", "Adam", "Hannah", "Ryan", "Sophie", "Ethan",
           "Olivia", "Noah", "Amelia", "Luke", "Isla", "Owen", "Zara"],
}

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
           ("jaune", "jaune"), ("gris", "grise"), ("rose", "rose"), ("violet", "violette"), ("marron", "marron")],
    "en": [("red", "red"), ("blue", "blue"), ("green", "green"), ("black", "black"), ("white", "white"),
           ("yellow", "yellow"), ("grey", "grey"), ("pink", "pink"), ("purple", "purple"), ("brown", "brown")],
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

# (situation, the object it calls for, other objects), each in French then English
COMMON_SENSE = {
    1: [(("Il pleuvait, alors il a pris son", "parapluie"), ("It was raining, so he took his", "umbrella")),
        (("Il faisait froid, alors elle a mis son", "manteau"), ("It was cold, so she put on her", "coat")),
        (("Pour couper le pain, il a pris un", "couteau"), ("To cut the bread, he took a", "knife")),
        (("Pour ouvrir la porte, elle a cherché sa", "clé"), ("To open the door, she looked for her", "key")),
        (("Pour écrire la lettre, il a pris un", "stylo"), ("To write the letter, he took a", "pen")),
        (("Le soleil brillait fort, alors elle a mis ses lunettes de", "soleil"),
         ("The sun was very bright, so she put on her", "sunglasses")),
        (("Il avait soif, alors il a bu un verre d'", "eau"), ("He was thirsty, so he drank a glass of", "water")),
        (("Pour voir dans le noir, elle a allumé la", "lampe"), ("To see in the dark, she turned on the", "light"))],
    2: [(("La soupe était trop chaude, alors il a attendu qu'elle", "refroidisse"),
         ("The soup was too hot, so he waited for it to", "cool")),
        (("Le verre est tombé par terre et il s'est", "cassé"), ("The glass fell on the floor and", "broke")),
        (("La plante n'avait pas reçu d'eau depuis des semaines, alors elle était", "morte"),
         ("The plant had not been watered for weeks, so it was", "dead")),
        (("Elle avait oublié de mettre son réveil, alors elle est arrivée en", "retard"),
         ("She forgot to set her alarm, so she arrived", "late")),
        (("Il a couru pendant une heure, alors il était très", "fatigué"),
         ("He ran for an hour, so he was very", "tired")),
        (("La glace est restée au soleil, alors elle a", "fondu"),
         ("The ice cream stayed in the sun, so it", "melted"))],
    3: [(("Le lait sentait mauvais parce qu'il était resté hors du frigo toute la", "nuit"),
         ("The milk smelled bad because it had been left out of the fridge all", "night")),
        (("Comme la batterie de son téléphone était vide, il l'a mis à", "charger"),
         ("Since his phone's battery was empty, he put it on to", "charge")),
        (("La route était couverte de glace, alors il a conduit très", "lentement"),
         ("The road was covered in ice, so he drove very", "slowly")),
        (("Elle a fermé les volets parce que la lumière l'empêchait de", "dormir"),
         ("She closed the shutters because the light kept her from", "sleeping")),
        (("Après la tempête, il a fallu réparer le", "toit"), ("After the storm, they had to repair the", "roof"))],
}

# (word, its opposite), level by how common the pair is
OPPOSITES = {
    1: [(("chaud", "froid"), ("hot", "cold")), (("grand", "petit"), ("big", "small")),
        (("jour", "nuit"), ("day", "night")), (("haut", "bas"), ("up", "down")),
        (("vrai", "faux"), ("true", "false")), (("ouvert", "fermé"), ("open", "closed")),
        (("blanc", "noir"), ("white", "black")), (("rapide", "lent"), ("fast", "slow")),
        (("plein", "vide"), ("full", "empty")), (("jeune", "vieux"), ("young", "old"))],
    2: [(("riche", "pauvre"), ("rich", "poor")), (("lourd", "léger"), ("heavy", "light")),
        (("dur", "mou"), ("hard", "soft")), (("propre", "sale"), ("clean", "dirty")),
        (("début", "fin"), ("beginning", "end")), (("gagner", "perdre"), ("win", "lose")),
        (("entrer", "sortir"), ("enter", "leave")), (("acheter", "vendre"), ("buy", "sell")),
        (("mouillé", "sec"), ("wet", "dry")), (("épais", "mince"), ("thick", "thin"))],
    3: [(("abondant", "rare"), ("abundant", "scarce")), (("généreux", "avare"), ("generous", "stingy")),
        (("concave", "convexe"), ("concave", "convex")), (("optimiste", "pessimiste"), ("optimist", "pessimist")),
        (("ancien", "moderne"), ("ancient", "modern")), (("accepter", "refuser"), ("accept", "refuse")),
        (("croissant", "décroissant"), ("increasing", "decreasing")), (("majorité", "minorité"),
                                                                       ("majority", "minority")),
        (("permettre", "interdire"), ("allow", "forbid")), (("fertile", "stérile"), ("fertile", "barren"))],
}

# (thing, the kind it is), French then English, level by how common
KINDS = {
    1: [(("Le chien", "animal"), ("A dog", "animal")), (("La pomme", "fruit"), ("An apple", "fruit")),
        (("La rose", "fleur"), ("A rose", "flower")), (("Le chêne", "arbre"), ("An oak", "tree")),
        (("La carotte", "légume"), ("A carrot", "vegetable")), (("Le piano", "instrument"),
                                                                ("A piano", "instrument"))],
    2: [(("Le saumon", "poisson"), ("A salmon", "fish")), (("L'aigle", "oiseau"), ("An eagle", "bird")),
        (("Le fer", "métal"), ("Iron", "metal")), (("Le marteau", "outil"), ("A hammer", "tool")),
        (("Le français", "langue"), ("French", "language")), (("Le football", "sport"), ("Football", "sport"))],
    3: [(("Le quartz", "minéral"), ("Quartz", "mineral")), (("La baleine", "mammifère"), ("A whale", "mammal")),
        (("Le lézard", "reptile"), ("A lizard", "reptile")), (("La grenouille", "amphibien"),
                                                              ("A frog", "amphibian")),
        (("L'hélium", "gaz"), ("Helium", "gas")), (("Le sonnet", "poème"), ("A sonnet", "poem"))],
}

# facts with one answer: (French prompt, answer, wrong answers), (English prompt, answer, wrong answers)
FACTS = {
    1: [(("Une semaine compte", "sept", ("cinq", "six", "huit")), ("A week has", "seven", ("five", "six", "eight"))),
        (("Une année compte", "douze", ("dix", "onze", "treize")),
         ("A year has", "twelve", ("ten", "eleven", "thirteen"))),
        (("L'eau gèle à zéro degré", "Celsius", ("Fahrenheit", "Kelvin", "Réaumur")),
         ("Water freezes at zero degrees", "Celsius", ("Fahrenheit", "Kelvin", "Réaumur"))),
        (("La Terre tourne autour du", "Soleil", ("Mars", "Jupiter", "Vénus")),
         ("The Earth goes around the", "Sun", ("Mars", "Jupiter", "Venus"))),
        (("Le chat est un animal qui fait", "miaou", ("ouaf", "meuh", "coin")),
         ("A cat is an animal that says", "meow", ("woof", "moo", "quack")))],
    2: [(("Une araignée a", "huit", ("six", "quatre", "dix")), ("A spider has", "eight", ("six", "four", "ten"))),
        (("Le symbole chimique de l'oxygène est", "O", ("H", "N", "C")),
         ("The chemical symbol of oxygen is", "O", ("H", "N", "C"))),
        (("La plus grande planète du système solaire est", "Jupiter", ("Mars", "Vénus", "Mercure")),
         ("The largest planet of the solar system is", "Jupiter", ("Mars", "Venus", "Mercury"))),
        (("Le petit de la vache est le", "veau", ("poulain", "agneau", "chevreau")),
         ("The young of a cow is a", "calf", ("foal", "lamb", "kid"))),
        (("La Révolution française a commencé en", "1789", ("1815", "1848", "1914")),
         ("The French Revolution began in", "1789", ("1815", "1848", "1914")))],
    3: [(("Le symbole chimique du fer est", "Fe", ("Ir", "F", "Pb")),
         ("The chemical symbol of iron is", "Fe", ("Ir", "F", "Pb"))),
        (("La première guerre mondiale s'est terminée en", "1918", ("1916", "1920", "1945")),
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

# topics for a thread a text comes back to: (the topic's sentences, its key word), French then English
TOPICS = {
    "fr": [(["Les abeilles jouent un rôle essentiel dans la pollinisation.",
             "Sans elles, de nombreuses cultures donneraient beaucoup moins de fruits."], "abeilles"),
           (["Le vélo est devenu un moyen de transport très populaire en ville.",
             "Beaucoup de gens l'utilisent désormais pour aller au travail."], "vélo"),
           (["Le chocolat est fabriqué à partir des fèves du cacaoyer.",
             "Il faut plusieurs étapes pour transformer ces fèves en tablettes."], "chocolat"),
           (["Les volcans se forment là où le magma remonte vers la surface.",
             "Certains restent endormis pendant des siècles avant de se réveiller."], "volcans"),
           (["Le thé est la boisson la plus bue au monde après l'eau.",
             "On le cultive surtout en Asie, sur des collines humides."], "thé"),
           (["Les phares guidaient autrefois les bateaux le long des côtes.",
             "Leur lumière se voyait à plusieurs kilomètres en mer."], "phares")],
    "en": [(["Bees play an essential part in pollination.",
             "Without them, many crops would give far less fruit."], "bees"),
           (["The bicycle has become a very popular way to get around town.",
             "Many people now ride one to work."], "bicycle"),
           (["Chocolate is made from the beans of the cacao tree.",
             "It takes several steps to turn those beans into bars."], "chocolate"),
           (["Volcanoes form where magma rises toward the surface.",
             "Some stay asleep for centuries before they wake again."], "volcanoes"),
           (["Tea is the most drunk drink in the world after water.",
             "It is grown mostly in Asia, on damp hillsides."], "tea"),
           (["Lighthouses once guided ships along the coast.",
             "Their light could be seen for miles out at sea."], "lighthouses")],
}

JOBS = {"fr": ["médecin", "boulanger", "pilote", "architecte", "professeur", "jardinier", "avocat", "infirmier",
               "musicien", "plombier"],
        "en": ["doctor", "baker", "pilot", "architect", "teacher", "gardener", "lawyer", "nurse", "musician",
               "plumber"]}
CITIES = {"fr": ["Lyon", "Nantes", "Lille", "Bordeaux", "Toulouse", "Marseille", "Strasbourg", "Rennes", "Nice",
                 "Grenoble", "Dijon", "Rouen"],
          "en": ["London", "Leeds", "Bristol", "Glasgow", "Boston", "Chicago", "Denver", "Seattle", "Toronto",
                 "Dublin", "Sydney", "Oxford"]}
ANIMALS = {"fr": ["chat", "chien", "cheval", "lapin", "oiseau", "poisson", "mouton", "renard"],
           "en": ["cat", "dog", "horse", "rabbit", "bird", "fish", "sheep", "fox"]}
WORDS_TO_REPEAT = {"fr": ["chat", "maison", "soleil", "bonjour", "rouge", "pomme", "train", "lune", "jardin", "musique"],
                   "en": ["cat", "house", "sun", "hello", "red", "apple", "train", "moon", "garden", "music"]}
