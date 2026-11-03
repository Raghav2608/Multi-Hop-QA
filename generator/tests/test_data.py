"""Hardcoded HotpotQA dev cases for the reader smoke tests.

Paragraphs are shortened excerpts of the Wikipedia paragraphs HotpotQA ships with each
question (gold paragraphs + one distractor)."""

# (question, gold answer, [(title, text), ...]) - list order = retrieval rank
CASES = [
    ("What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
     "Chief of Protocol",
     [("Kiss and Tell (1945 film)",
       "Kiss and Tell is a 1945 American comedy film starring then 17-year-old Shirley Temple as Corliss Archer."),
      ("Shirley Temple",
       "Shirley Temple Black (April 23, 1928 - February 10, 2014) was an American actress, singer, dancer, "
       "businesswoman, and diplomat. As an adult, she was named United States ambassador to Ghana and to "
       "Czechoslovakia and also served as Chief of Protocol of the United States."),
      ("Meet Corliss Archer",
       "Meet Corliss Archer is an American radio sitcom that aired on CBS from 1943 to 1956.")]),
    ("The director of the romantic comedy \"Big Stone Gap\" is based in what New York city?",
     "Greenwich Village, New York City",
     [("Big Stone Gap (film)",
       "Big Stone Gap is a 2014 American drama romantic comedy film written and directed by Adriana Trigiani. "
       "The story is set in the actual Virginia town of Big Stone Gap circa 1970s."),
      ("Adriana Trigiani",
       "Adriana Trigiani is an Italian American best-selling author of sixteen books, television writer, "
       "film director, and entrepreneur based in Greenwich Village, New York City."),
      ("Big Stone Gap, Virginia",
       "Big Stone Gap is a town in Wise County, Virginia, United States.")]),
    ("2014 S/S is the debut album of a South Korean boy group that was formed by who?",
     "YG Entertainment",
     [("2014 S/S",
       "2014 S/S is the debut album of South Korean group WINNER. It was released on August 12, 2014."),
      ("Winner (band)",
       "Winner, often stylized as WINNER, is a South Korean boy group formed in 2013 by YG Entertainment "
       "and debuted in 2014."),
      ("Big Bang (South Korean band)",
       "Big Bang is a South Korean boy band that debuted in 2006.")]),
]
