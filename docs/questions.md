# Questions à poser à la collègue

Aucune valeur de son tableau ici : seulement les questions.

1. **Quelle heure est la bonne ?** L'heure du nom de fichier est toujours en avance d'une heure sur la colonne
   `datetime`. D'avril à fin octobre, elle est égale à `datetime_corrected` ; en mars et en novembre, elle est en
   avance d'une heure sur `datetime_corrected` aussi.
   *En attendant :* l'outil affiche l'heure du nom de fichier et garde toutes ses colonnes. Pour en utiliser une
   autre : `datetime_column` dans le fichier de réglages.
2. **Veut-elle cacher le score pendant la vérification ?** C'est conseillé si elle publie la précision de BirdNET à
   partir de ses réponses : voir un score élevé pousse à répondre « oui ».
   *En attendant :* le score est affiché ; la case « Show BirdNET's score before I answer » le cache.
3. **Quel ordinateur utilise-t-elle ?** Les outils n'ont été testés que sous Linux.
