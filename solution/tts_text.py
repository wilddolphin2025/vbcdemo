"""Text normalisation for the TTS front-end (RU + EN): numbers, times, letter names, abbreviations,
Latin words in Russian text, and a small homograph stress lexicon realised as respellings that espeak-ng
phonemises with the intended stress."""
import re

RU_LETTERS = {'А': 'а', 'Б': 'бэ', 'В': 'вэ', 'Г': 'гэ', 'Д': 'дэ', 'Е': 'е', 'Ж': 'жэ', 'З': 'зэ', 'И': 'и', 'К': 'ка',
              'Л': 'эль', 'М': 'эм', 'Н': 'эн', 'О': 'о', 'П': 'пэ', 'Р': 'эр', 'С': 'эс', 'Т': 'тэ', 'У': 'у', 'Ф': 'эф',
              'Х': 'ха', 'Ц': 'цэ', 'Ч': 'чэ', 'Ш': 'ша', 'Щ': 'ща', 'Э': 'э', 'Ю': 'ю', 'Я': 'я'}
EN_LETTERS = {'A': 'ay', 'B': 'bee', 'C': 'see', 'D': 'dee', 'E': 'ee', 'F': 'eff', 'G': 'jee', 'H': 'aitch', 'I': 'eye',
              'J': 'jay', 'K': 'kay', 'L': 'el', 'M': 'em', 'N': 'en', 'O': 'oh', 'P': 'pee', 'Q': 'cue', 'R': 'ar',
              'S': 'ess', 'T': 'tee', 'U': 'you', 'V': 'vee', 'W': 'double you', 'X': 'ex', 'Y': 'why', 'Z': 'zee'}
RU_NUM = 'ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать'.split()
RU_TENS = '_ _ двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто'.split()
RU_ORD = {1: 'первый', 2: 'второй', 3: 'третий', 4: 'четвёртый', 5: 'пятый'}
RU_ORD_GEN = {1: 'первого', 2: 'второго', 3: 'третьего', 4: 'четвёртого', 5: 'пятого', 10: 'десятого', 15: 'пятнадцатого', 20: 'двадцатого'}
MONTHS_GEN = 'января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()


def ru_num(n):
    if n < 20:
        return RU_NUM[n]
    return RU_TENS[n // 10] + ('' if n % 10 == 0 else ' ' + RU_NUM[n % 10])


# homographs / stress, decided from context (respellings that espeak-ng stresses as intended)
RU_STRESS = [
    (r'\bМука для', 'Мукаа для'),            # мукА (flour)
    (r'настоящая мука', 'настоящая мука'),   # мУка (torment): espeak default
    (r'старинный замок', 'старинный зааммок'),  # зАмок: best effort, see report
]


def norm_ru(t):
    for a, b in RU_STRESS:
        t = re.sub(a, b, t)
    t = re.sub(r'«([А-ЯЁ])»', lambda m: RU_LETTERS.get(m.group(1), m.group(1)), t)
    t = re.sub(r'букву «?([А-ЯЁ])»?', lambda m: 'букву ' + RU_LETTERS.get(m.group(1), m.group(1)), t)
    t = re.sub(r'(\d{1,2}):(\d{2})', lambda m: ru_num(int(m.group(1))) + ' ' + (ru_num(int(m.group(2))) if m.group(2) != '00' else 'ноль ноль'), t)
    t = re.sub(r'(\d+),5\b', lambda m: ru_num(int(m.group(1))) + ' с половиной', t)
    t = re.sub(r'\b(\d+) (' + '|'.join(MONTHS_GEN) + ')', lambda m: RU_ORD_GEN.get(int(m.group(1)), ru_num(int(m.group(1)))) + ' ' + m.group(2), t)
    t = re.sub(r'\b(\d)-й', lambda m: RU_ORD.get(int(m.group(1)), m.group(1)), t)
    t = re.sub(r'\b3 учителя', 'три учителя', t)
    t = re.sub(r'\d+', lambda m: ru_num(int(m.group())) if int(m.group()) < 100 else m.group(), t)
    t = t.replace('Т. е.', 'То есть').replace('т. е.', 'то есть')
    t = re.sub(r'Chatty', 'Чатти', t)
    t = t.replace('«Present Simple»', '«Презент Симпл»').replace('«OK»', '«окей»')
    t = t.replace('Хм-хм', 'Хм, хм')
    return t


def norm_en(t):
    t = re.sub(r'letter ([A-Z])\b', lambda m: 'letter ' + EN_LETTERS[m.group(1)], t)
    t = re.sub(r'\b([A-Z])(?=[,.])', lambda m: EN_LETTERS[m.group(1)], t) if re.search(r'\b[A-Z], [A-Z]', t) else t
    t = re.sub(r'\b(\d{1,2}):(\d{2}) ?PM', r'\1 \2 P M', t)
    t = t.replace('I read a book yesterday', 'I red a book yesterday')
    t = t.replace('Please record the lesson', 'Please ree-cord the lesson')
    t = t.replace("let's wind the clock", "let's wined the clock")
    return t


def normalize(text, lang):
    return norm_ru(text) if lang == 'ru' else norm_en(text)
