"""Ground-truth decisions for the rule-compare form (2026-11-28): each with two rules and examples across contexts."""
import json

D = []
def d(id, title, q, a, b, rec, why, ex, detail=""):
    D.append({"id": id, "title": title, "q": q, "a": a, "b": b, "rec": rec, "why": why, "ex": ex, "detail": detail})

d("OD-01", "Million and billion", "A number under 10 followed by million, billion or trillion.", "Digits: 7 billion", "Words: seven billion", "A",
  "the data already writes 1.5 million and 20 million",
  [("Model size", "Llama has 7 billion parameters.", "Llama has seven billion parameters."),
   ("Population", "Israel has about 10 million people, and Jerusalem nearly 1 million.", "Israel has about 10 million people, and Jerusalem nearly one million."),
   ("Money", "The round raised 3 billion dollars.", "The round raised three billion dollars."),
   ("Context window", "It has a 1 million token context window.", "It has a one million token context window."),
   ("Rough guess", "Maybe 2 or 3 million downloads.", "Maybe two or three million downloads."),
   ("Next to a decimal", "From 1.5 million to 2 million users.", "From 1.5 million to two million users."),
   ("Idiom", "A 1 in a million chance.", "A one in a million chance.")])

d("OD-02", "Decimals", "A number with a decimal point, said aloud as 'two point four'.", "Digits: 2.4", "As said: two point four", "A",
  "v2 writes digits, and the numbers rule says so",
  [("Score", "WER dropped to 4.2%.", "WER dropped to four point two percent."),
   ("Measurement", "The baby weighs 7.3 kilos.", "The baby weighs seven point three kilos."),
   ("Software version", "Upgrade to Python 3.12.", "Upgrade to Python three point twelve."),
   ("Model version", "Try DeepSeek 4.1 Flash.", "Try DeepSeek four point one Flash."),
   ("Price", "It costs 4.50 NIS.", "It costs four fifty NIS."),
   ("Formula", "Set the temperature to 0.7.", "Set the temperature to zero point seven."),
   ("Grade or rating", "The app has a 4.8 rating.", "The app has a four point eight rating."),
   ("Under one", "A learning rate of 0.0001.", "A learning rate of zero point zero zero zero one.")])

d("OD-03", "A sentence that starts with a number", "When a number is the first word of a sentence.", "Digits allowed: 20 minutes later", "Words at the start: Twenty minutes later", "A",
  "one digits rule everywhere, so the same spoken word never has two targets",
  [("Time", "20 minutes later, the bus came.", "Twenty minutes later, the bus came."),
   ("Year", "1948 changed everything.", "Nineteen forty-eight changed everything."),
   ("Count", "12 people came to the meeting.", "Twelve people came to the meeting."),
   ("Small number", "Three things went wrong.", "Three things went wrong."),
   ("Percentage", "40% of the takes were rejected.", "Forty percent of the takes were rejected."),
   ("Model", "GPT-5 was released in August.", "GPT-5 was released in August.")])

d("OD-04", "Ordinals", "First, second, twenty-first and so on.", "Words under 10, digits from 10: the third, the 21st", "Digits always: the 3rd, the 21st", "A",
  "matches the cardinal rule (three, 12)",
  [("Floor", "I live on the third floor; she lives on the 14th.", "I live on the 3rd floor; she lives on the 14th."),
   ("Century", "In the 19th century.", "In the 19th century."),
   ("Rank", "We came second, they came 11th.", "We came 2nd, they came 11th."),
   ("Date", "On 21 March (said 'the twenty-first of March').", "On 21 March."),
   ("Attempt", "It worked on the fifth try.", "It worked on the 5th try."),
   ("Anniversary", "Our 25th anniversary.", "Our 25th anniversary.")])

d("OD-05", "Ranges", "A range where one end is under 10 and the other is 10 or more.", "All digits: between 5 and 12", "Each end by its own rule: between five and 12", "A",
  "a range reads as one number pair",
  [("Ages", "Children aged 5 to 12.", "Children aged five to 12."),
   ("Time", "It takes 8 to 15 minutes.", "It takes eight to 15 minutes."),
   ("Count", "Between 3 and 20 takes a day.", "Between three and 20 takes a day."),
   ("Both small", "Two or three times.", "Two or three times."),
   ("Both large", "Between 40 and 60 hours.", "Between 40 and 60 hours."),
   ("Price", "From 9 to 15 dollars.", "From nine to 15 dollars.")])

d("OD-06", "Units after a number", "Units such as grams, kilometres, megabytes, hertz.", "Everyday units in words, tech units abbreviated: 250 grams, 48 kHz", "Every unit abbreviated: 250 g, 48 kHz", "A",
  "you say 'grams'; the October decision",
  [("Cooking", "Add 250 grams of flour.", "Add 250 g of flour."),
   ("Distance", "It's 12 kilometres from here.", "It's 12 km from here."),
   ("Speed", "We drove at 110 kilometres an hour.", "We drove at 110 km/h."),
   ("Audio", "Record at 48 kHz.", "Record at 48 kHz."),
   ("Storage", "The model is 600 MB.", "The model is 600 MB."),
   ("Latency", "The delay is 50 milliseconds.", "The delay is 50 ms."),
   ("Weight", "He lost 5 kilos.", "He lost 5 kg."),
   ("Volume", "Drink 2 litres a day.", "Drink 2 L a day.")])

d("OD-07", "Temperatures", "A temperature in Celsius.", "27C", "27 degrees", "A",
  "your pick of 2026-11-01",
  [("Weather", "It's 34C in Jerusalem today.", "It's 34 degrees in Jerusalem today."),
   ("Fever", "The baby has 38.5C.", "The baby has 38.5 degrees."),
   ("Cooking", "Bake at 180C.", "Bake at 180 degrees."),
   ("Below zero", "It was minus 5C in Svalbard.", "It was minus 5 degrees in Svalbard."),
   ("CPU", "The GPU runs at 80C.", "The GPU runs at 80 degrees.")])

d("OD-08", "Spelling", "Words that differ between British and American English.", "British: colour, programme, organise", "American: color, program, organize", "A",
  "your corpus and the house style are British; books keep their own spelling",
  [("Everyday", "The colour of the sofa.", "The color of the sofa."),
   ("TV", "A documentary programme.", "A documentary program."),
   ("Verb", "We need to organise the files.", "We need to organize the files."),
   ("Software (always 'program')", "Run the program again.", "Run the program again."),
   ("Measure", "Ten kilometres of road.", "Ten kilometers of road."),
   ("Centre", "The city centre.", "The city center."),
   ("Licence (noun)", "A driving licence.", "A driving license.")],
  "Book texts from Standard Ebooks and Hugging Face keep their own spelling either way.")

d("OD-09", "Small money", "Cents, agorot and pence.", "Words: 50 cents, 30 agorot", "Decimal of the main unit: $0.50, 0.30 NIS", "A",
  "you say 'fifty cents'",
  [("Tip", "It costs 50 cents per call.", "It costs $0.50 per call."),
   ("Shekel coins", "Do you have 10 agorot?", "Do you have 0.10 NIS?"),
   ("API price", "About 6 cents per thousand sentences.", "About $0.06 per thousand sentences."),
   ("Mixed", "Five shekels fifty (5.50 NIS).", "5.50 NIS."),
   ("UK", "A 20 pence coin.", "A £0.20 coin.")])

d("OD-10", "Derekh or derech", "The Hebrew word for 'road' or 'way'.", "Derekh in street names, derech as a word: Derekh Hebron; that's the derech", "Derech everywhere: Derech Hebron", "A",
  "your correction of 2026-11-12 and the street-name rule",
  [("Street", "Take Derekh Hebron south.", "Take Derech Hebron south."),
   ("Highway", "Derekh Begin is jammed.", "Derech Begin is jammed."),
   ("Way of life", "That's not the derech.", "That's not the derech."),
   ("Off the path", "He went off the derech.", "He went off the derech.")])

d("OD-11", "Tech names with odd spelling", "Product and project names written oddly.", "Vendor form: n8n, Next.js, llama.cpp", "Spoken form: n eight n, Next JS, llama C P P", "A",
  "the model should write what you would type",
  [("Automation", "Set it up in n8n.", "Set it up in n eight n."),
   ("Web", "The site is built on Next.js.", "The site is built on Next JS."),
   ("Local models", "Run it with llama.cpp.", "Run it with llama C P P."),
   ("Smart home", "Pair it through Zigbee2MQTT.", "Pair it through Zigbee two MQTT."),
   ("File", "Update the README.md.", "Update the readme dot md."),
   ("Version", "It needs GPT-5.", "It needs GPT five.")])

d("OD-12", "Abbreviations", "Titles and Latin abbreviations.", "As said: Doctor Cohen, for example", "Abbreviated: Dr. Cohen, e.g.", "A",
  "the target follows what is said aloud",
  [("Title", "Doctor Cohen will see you.", "Dr. Cohen will see you."),
   ("Example", "Fruit, for example apples.", "Fruit, e.g. apples."),
   ("List", "Pens, paper, et cetera.", "Pens, paper, etc."),
   ("Said as letters", "Use the IDF app.", "Use the IDF app."),
   ("Mister", "Mister Levi called.", "Mr. Levi called."),
   ("Versus", "Maccabi versus Hapoel.", "Maccabi vs. Hapoel.")],
  "If you actually say 'Dr' or 'e g', that is what gets written under A.")

d("OD-13", "Romanised Hebrew: ch, h or kh", "The Hebrew letters chet and khaf in English letters.", "Word by word, as settled so far: kupat cholim, cheshbon, mehanekh", "One rule: ch for both: kupat cholim, cheshbon, mechanech", "A",
  "a blanket rule would rewrite spellings already settled",
  [("Health fund", "Book it through the kupat cholim.", "Book it through the kupat cholim."),
   ("Account", "Send me the cheshbon.", "Send me the cheshbon."),
   ("Teacher", "The mehanekh called.", "The mechanech called."),
   ("Baby clinic", "We went to tipat halav.", "We went to tipat chalav."),
   ("Apostrophe", "The vaad bayit meets tonight.", "The va'ad bayit meets tonight.")])

d("OD-14", "Foods with an English spelling", "Dishes that have a standard English spelling.", "English spelling: couscous, schnitzel, tahini", "Hebrew romanisation: kuskus, shnitzel, techina", "A",
  "the English form is what v2 already writes",
  [("Lunch", "Schnitzel and couscous again.", "Shnitzel and kuskus again."),
   ("Sauce", "Extra tahini, please.", "Extra techina, please."),
   ("Sandwich", "A pastrami sandwich.", "A pastrama sandwich."),
   ("Only Hebrew", "A bowl of ptitim.", "A bowl of ptitim.")])

d("OD-15", "Unsure casing of 15 Hebrew terms", "dati leumi, krembo, Sderot, yedidim, mada, masorti and others.", "Lower case as listed (place names still capitalised)", "Go through them one by one with me", "A",
  "a short list; lower case is the default for common nouns",
  [("Community", "They're dati leumi.", "(decide per term)"),
   ("Snack", "A krembo in winter.", "(decide per term)"),
   ("Place", "We drove to Sderot.", "(decide per term)")])

d("OD-16", "Meytal or Meital", "A first name with two spellings.", "Meital", "Meytal", "A", "the rewrite was added on 2026-11-09",
  [("Name", "Meital is coming over.", "Meytal is coming over.")])

d("OD-17", "Model size as a description", "A model size used before 'model'.", "As said: a 3B model; a 7 billion parameter model", "Always short: a 3B model", "A",
  "the audio decides",
  [("Short", "A 3B model runs on the phone.", "A 3B model runs on the phone."),
   ("Long", "A 7 billion parameter model.", "A 7B model."),
   ("Hyphen", "A 175 billion parameter model.", "A 175B model."),
   ("In a name", "Parakeet TDT 0.6B v2.", "Parakeet TDT 0.6B v2.")])

d("OD-18", "Commas in numbers", "Thousands separators in counts.", "Comma from 1,000: 1,500 takes", "Comma from 10,000 only: 1500 takes, 12,000 takes", "A",
  "the numbers rule writes 1,500",
  [("Count", "We have 1,500 takes.", "We have 1500 takes."),
   ("Large", "About 12,000 sentences.", "About 12,000 sentences."),
   ("Money", "It cost 2,400 NIS.", "It cost 2400 NIS."),
   ("Year (never a comma)", "In 2026.", "In 2026."),
   ("Model number (never)", "An RTX 4090.", "An RTX 4090.")])

d("OD-19", "Decades", "Decades such as the 1990s.", "Digits: the 1990s", "As said: the nineties", "B",
  "'the nineties' is an idiom; the target follows the speech",
  [("Said short", "Back in the 1990s.", "Back in the nineties."),
   ("Said long", "In the 1980s.", "In the nineteen eighties."),
   ("Century", "In the 2000s.", "In the two thousands."),
   ("Age", "She's in her 40s.", "She's in her forties.")])

d("OD-20a", "Sports scores", "Results of matches.", "Digits with a hyphen: 3-0", "Words: three nil", "A",
  "scores are written as digits in every newspaper",
  [("Football", "Maccabi won 3-0.", "Maccabi won three nil."),
   ("Draw", "It finished 1-1.", "It finished one all."),
   ("Basketball", "They lost 88-91.", "They lost eighty-eight to ninety-one."),
   ("Said 'to'", "A 2 to 1 win.", "A two to one win.")])

d("OD-20b", "Times of day", "Clock times.", "As said: 14:30 when said 'fourteen thirty', 2:30 pm when said 'two thirty'", "Always 24-hour digits: 14:30", "A",
  "the target follows the speech",
  [("24-hour", "The train leaves at 14:30.", "The train leaves at 14:30."),
   ("Said 'half two'", "Meet at half two.", "Meet at 14:30."),
   ("Morning", "At 7am.", "At 07:00."),
   ("O'clock", "At 9 o'clock.", "At 09:00.")])

d("OD-20c", "Fractions", "Fractions said aloud.", "Words: half, a third, three quarters", "Digits: 1/2, 1/3, 3/4", "A",
  "fractions are said as words",
  [("Recipe", "Add half a cup.", "Add 1/2 a cup."),
   ("Share", "A third of the takes.", "1/3 of the takes."),
   ("Time", "Three quarters of an hour.", "3/4 of an hour."),
   ("Mixed number", "Two and a half years.", "2 1/2 years.")])

d("OD-20d", "Ratios, aspect ratios and dimensions", "Numbers joined by 'by', 'to' or 'x'.", "Symbols: 16:9, 4x4, 1080p", "As said: sixteen by nine, four by four", "A",
  "the written form is the one people type",
  [("Screen", "A 16:9 screen.", "A sixteen by nine screen."),
   ("Car", "A 4x4.", "A four by four."),
   ("Resolution", "Record in 1080p.", "Record in ten eighty p."),
   ("Odds", "Odds of 3 to 1.", "Odds of three to one.")])

d("OD-21", "OK or Okay", "The word okay.", "Okay", "OK", "B", "v2 writes OK",
  [("Reply", "OK, send it.", "Okay, send it."),
   ("Question", "Is that OK?", "Is that okay?")])

groups, sug = [], {}
for x in D:
    rows = [{"context": c, "a": a, "b": b} for c, a, b in x["ex"]]
    # OD-21: A and B examples were written swapped above; fix by rule
    if x["id"] == "OD-21":
        rows = [{"context": r["context"], "a": r["b"], "b": r["a"]} for r in rows]
    groups.append({"name": f"{x['id'][3:]}. {x['title']}", "items": [{"id": x["id"], "label": x["q"], "detail": x["detail"],
                   "rule_a": x["a"], "rule_b": x["b"], "examples": rows}]})
    sug[x["id"]] = {"choice": x["rec"], "reason": x["why"]}
json.dump({"title": "Ground-truth formatting rules", "groups": groups}, open("decisions/rc-items.json", "w"), indent=1)
json.dump(sug, open("decisions/rc-suggest.json", "w"), indent=1)
print(len(groups), sum(len(g["items"][0]["examples"]) for g in groups))
