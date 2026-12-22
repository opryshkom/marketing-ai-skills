#!/usr/bin/env python3
"""Text Rescue check: finds typical AI tells. Remarks are hints, not a verdict.
Usage: python3 check.py text.txt [--fix] [--quiet] [--source speech.txt]"""
import argparse, re, statistics, sys

LANG = 'ru'
RU = {
 'штамп': r'''в (?:современном|сегодняшнем|быстро меняющемся) мире|в эпоху|на сегодняшний день|в условиях (?:высокой |жёсткой |жесткой )?конкуренции|(?:важно|стоит|следует|необходимо|нужно) (?:отметить|подчеркнуть|понимать|учитывать|помнить)|нельзя не (?:отметить|упомянуть)|не секрет, что|игра\w+ (?:ключев|важн|решающ|значительн|центральн)\w+ роль|неотъемлем\w+ част\w+|краеугольн\w+|раскры\w+ (?:весь |свой |ваш )?потенциал|на новый уровень|новые (?:горизонты|возможности)|погру[зж]\w+ в|эксперты (?:считают|отмечают)|исследования показывают|таким образом,|в заключение|подводя итог|подытож\w+|знаков\w+ событи\w+|важн\w+ вех\w+|поворотн\w+ момент\w*|идеальн\w+ (?:решени|выбор|баланс)\w*|широк\w+ спектр\w*''',
 'оценка без факта': r'''уникальн\w+|инновационн\w+|бесшовн\w+|многогранн\w+|передов\w+|революционн\w+|непревзойд\w+|невероятн\w+|беспрецедентн\w+|комплексн\w+ (?:подход|решени)\w*|эффективн\w+|ключев\w+''',
 'канцелярит': r'''явля(?:ется|ются)|представля\w+ собой|осуществля\w+|данн(?:ый|ая|ое|ого|ому|ую)|вышеуказанн\w+|в целях|на (?:регулярной|постоянной|ежедневной) основе|способств\w+|обеспечива\w+''',
 'контраст «не X, а Y»': r'''не (?:просто|только)\b[^.!?\n]{1,70}?(?:,\s*(?:а|но)\b|[-–—]\s*это)|это не [^.!?\n]{1,50}[.,–—-]\s*это''',
 'анонс': r'''давайте (?:разбер|рассмотр|погруз)\w+|(?:и )?вот почему|но есть (?:один )?нюанс|в этой статье мы''',
 'хвост с деепричастием': r''',\s*(?:подч[её]ркивая|отражая|обеспечивая|создавая|позволяя|демонстрируя|делая|открывая|превращая)\b''',
 'толкование': r'''то есть|иными словами|другими словами|проще говоря|иначе говоря''',
 'вопрос самому себе': r'''(?:результат|итог|секрет|почему|зачем|причина)\?\s+\w''',
 'след чата': r'''как (?:языковая модель|ии)|надеюсь, это (?:помо|поле)\w+|если хотите, (?:я )?могу|вот (?:готовый|ваш) (?:текст|вариант)|utm_source=chatgpt''',
}
EN = {
 'stock phrase': r'''in today's (?:\w+[- ]){0,3}world|in an era of|ever-(?:evolving|changing)|(?:it's|it is) (?:important|worth|crucial) (?:to )?(?:not\w+|mention\w*|remember\w*)|that being said|at its core|at the end of the day|(?:play|serv)\w* (?:as )?an? (?:pivotal|crucial|vital|key|significant) (?:role|part)|testament to|underscor\w+|shed\w* light on|experts (?:say|believe|agree)|studies show|in conclusion|ultimately,|moreover|furthermore|pivotal moment|broader trend\w*|look no further|whether you're|next level|game[- ]chang\w+''',
 'AI word': r'''delv\w+|leverag\w+|harness\w*|foster\w*|unlock\w*|elevat\w+|streamlin\w+|empower\w*|bolster\w*|showcas\w+|seamless\w*|robust|cutting-edge|innovative|transformative|revolutioni[sz]\w+|vibrant|pivotal|intricate|meticulous\w*|indulg\w+|nestled|curated|immers\w+|tapestry|realm|landscape|hidden gem\w*|boasts?|embark\w*|captivat\w+|unparalleled''',
 'contrast "not X, but Y"': r'''(?:not|isn't|aren't|more than) (?:just|only|merely|simply|about)?\b[^.!?\n]{1,70}?(?:[,;–—-]\s*(?:but|it's|it is|we're|they're|this is)\b)|(?:it's|this is|that's) not [^.!?\n]{1,50}\.\s*(?:it's|this is|that's)\b''',
 'announcement': r'''let's (?:dive|explore|break)\w*|here's (?:the thing|why|how)|dive (?:in|into|deep)''',
 '-ing tail': r''',\s*(?:highlighting|ensuring|reflecting|underscoring|emphasi[sz]ing|creating|showcasing|making|allowing|fostering|providing|offering)\b''',
 'gloss': r'''that is,|in other words|meaning that|put simply''',
 'question to yourself': r'''(?:the (?:result|answer|secret|best part|catch)|why)\?\s+\w''',
 'chat leftover': r'''as an ai|i hope this helps|let me know if you|here(?:'s| is) (?:a|the|your) (?:revised|polished|draft)|certainly!|great question|utm_source=chatgpt''',
}
MSG = {'ru': dict(dash='длинное или среднее тире', bold='жирный или курсив', head='разметка заголовков', emoji='эмодзи в начале строки', label='пункты «Слово: пояснение»', triple='тройка однородных', hy='тире чаще, чем раз на абзац', even='предложения почти одной длины, проверьте ритм', long='очень длинное предложение', fixed='исправлено автоматически', ok='Замечаний нет.', hint='Это подсказки, а не приговор: решайте по смыслу.', part='осталось слов без паразитов', short='МАЛО: похоже, текст сокращён. Найдите пропавшие примеры и детали', gone='пропали цифры и имена', new='новые слова, которых не было в речи', must='УБРАТЬ', look='ПОСМОТРЕТЬ'),
       'en': dict(dash='em or en dash', bold='bold or italics', head='heading markup', emoji='emoji at line start', label='"Word: explanation" bullets', triple='group of three', hy='more than one dash per paragraph', even='sentences are almost the same length, check the rhythm', long='very long sentence', fixed='fixed automatically', ok='No remarks.', hint='These are hints, not a verdict: decide by meaning.', part='words kept, fillers excluded', short='LOW: the text looks shortened. Find the missing examples and details', gone='missing numbers and names', new='new words that were not in the speech', must='REMOVE', look='REVIEW')}[LANG]
EMOJI = r'[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]\uFE0F?'

def fix(t):
    t = re.sub(r'(?<=\d)[ \u00a0]?[–—][ \u00a0]?(?=\d)', '-', t)
    t = re.sub(r'(?m)^([ \t]*)[–—][ \u00a0]*', r'\1- ', t)
    t = re.sub(r'[ \u00a0]*[–—][ \u00a0]*(?=\n|$)', ' -', t)
    t = re.sub(r'[ \u00a0]*[–—][ \u00a0]*', ' - ', t)
    t = re.sub(r'\*\*(\S(?:.*?\S)?)\*\*|__(\S(?:.*?\S)?)__', lambda m: m[1] or m[2], t)
    t = re.sub(r'(?m)^#{1,6}[ \t]+', '', t)
    t = re.sub(r'(?m)^(?:-{3,}|\*{3,})[ \t]*\n?', '', t)
    return t if LANG == 'ru' else t.translate({0x201c: '"', 0x201d: '"', 0x2018: "'", 0x2019: "'"})

FILL = set(('''ну вот типа короче э эм а-а как бы блин значит это там так сказать прям просто вообще собственно допустим''' if LANG == 'ru' else
            '''um uh er like so well you know i mean kind of sort basically actually just really yeah right okay literally''').split())
def words(t): return [w.lower().replace('ё', 'е') for w in re.findall(r"[^\W\d_]+(?:['-][^\W\d_]+)*|\d+(?:[.,]\d+)?", t.replace('\u2019', "'"))]
def stem(w): return w if len(w) < 4 else w[:max(3, len(w) - 3)] if len(w) < 9 else w[:6]

def compare(src, out):
    """Has the dictation kept its content?"""
    a, b = [w for w in words(src) if w not in FILL], [w for w in words(out) if w not in FILL]
    if not a: return
    k = round(100 * len(b) / len(a))
    print(f"{MSG['part']}: {k}%" + (f"\n  {MSG['short']}" if k < 75 else ''))
    sa, sb = {stem(w) for w in a}, {stem(w) for w in b}
    key = [w for w in dict.fromkeys(a) if w[0].isdigit() or (LANG == 'ru' and re.match('[a-z]', w))]
    key += [w.lower() for w in dict.fromkeys(re.findall(r'(?<![.!?] )(?<!^)\b[A-ZА-ЯЁ]\w{2,}', src))]
    gone = [w for w in dict.fromkeys(key) if stem(w.replace('ё', 'е')) not in sb]
    if gone: print(f"  {MSG['gone']}: " + ', '.join(gone))
    new = [w for w in dict.fromkeys(b) if len(w) > 3 and not any(x.startswith(stem(w)[:4]) for x in sa | set(a))]
    if new: print(f"  {MSG['new']}: " + ', '.join(new))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file'); p.add_argument('--fix', action='store_true', help='replace long dashes, strip markup')
    p.add_argument('--quiet', action='store_true', help='formatting only, no remarks about wording')
    p.add_argument('--source', help='dictation the text was made from')
    a = p.parse_args()
    raw = open(a.file, encoding='utf-8').read()
    must, look = [], []
    n = len(re.findall('[–—]', raw)); must += [(MSG['dash'], n, '')] * bool(n)
    n = len(re.findall(r'\*\*\S.*?\*\*|__\S.*?__', raw)); must += [(MSG['bold'], n, '')] * bool(n)
    n = len(re.findall(r'(?m)^#{1,6} ', raw)); must += [(MSG['head'], n, '')] * bool(n)
    n = len(re.findall(r'(?m)^[ \t]*(?:[-*•]|\d+[.)])?[ \t]*' + EMOJI, raw)); must += [(MSG['emoji'], n, '')] * bool(n)
    if a.fix:
        new = fix(raw)
        if new != raw:
            open(a.file, 'w', encoding='utf-8').write(new)
            print(MSG['fixed'] + ':', ', '.join(f'{m} x{n}' for m, n, _ in must if m != MSG['emoji']) or 'typography')
        must = [q for q in must if q[0] == MSG['emoji']]
        raw = new
    t = raw.replace('\u2019', "'")
    for name, rx in (RU if LANG == 'ru' else EN).items():
        hit = [re.sub(r'\s+', ' ', m[0]).strip(' ,') for m in re.finditer(r'(?<!\w)(?:' + rx + ')' if not rx.startswith(',') else rx, t, re.I)]
        if hit:
            (must if name in ('след чата', 'chat leftover') else look).append((name, len(hit), '; '.join(dict.fromkeys(hit))))
    n = len(re.findall(r'(?m)^[ \t]*(?:[-*•]|\d+[.)])[ \t]+[*_]*[^\s:.][^:.\n]{1,40}:[*_]*[ \t]+\w', t))
    if n > 1: look.append((MSG['label'], n, ''))
    tri = [m[0] for m in re.finditer(r"\b(?!\w+, так и )[\w'-]+, [\w'-]+,? (?:и|and) [\w'-]+", t)]
    if tri: look.append((MSG['triple'], len(tri), '; '.join(tri[:6])))
    paras = [q for q in re.split(r'\n\s*\n', t) if q.strip()]
    n = sum(len(re.findall(r'(?<=\S) [-–—] (?=\S)', q)) > 1 for q in paras)
    if n: look.append((MSG['hy'], n, ''))
    sents = [q for q in re.split(r'(?<=[.!?…])\s+|\n+', t) if len(q.split()) > 1]
    ln = [len(q.split()) for q in sents]
    if len(ln) >= 6 and statistics.pstdev(ln) / statistics.mean(ln) < .3: look.append((MSG['even'], 1, ''))
    for q in sents:
        if len(q.split()) > 32: look.append((MSG['long'], len(q.split()), ' '.join(q.split()[:8]) + '...'))
    if a.quiet: look = []
    for title, rows in ((MSG['must'], must), (MSG['look'], look)):
        if rows:
            print(title)
            for m, n, e in rows: print(f'  {m} x{n}' + (f': {e}' if e else ''))
    if a.source: compare(open(a.source, encoding='utf-8').read(), raw)
    print(MSG['hint'] if look else MSG['ok'] if not must else '')

if __name__ == '__main__':
    main()
