"""Build the versioned benchmark inputs and lock the source/reference checksums."""

from hashlib import sha256
import json
from pathlib import Path
import re
import textwrap

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve().parent
DATA = HERE / 'dataset'
SOURCE = DATA / 'source'
SAMPLES = HERE.parents[1] / 'data/sample'
QUICK = ['Tổng quan và mục đích', 'Đối tượng độc giả', 'Luận điểm và giá trị cốt lõi', 'Kết luận']
CLOSING = 'Đại ý / Thông điệp & Bài học Cốt lõi'


def fact(question, answer, patterns, evidence, critical=False, contradictions=()):
    return dict(question=question, answer=answer, patterns=patterns, evidence=evidence,
                critical=critical, contradictions=list(contradictions))


def paragraphs(*items):
    return '\n\n'.join(items) + '\n'


def pdf_text(path, body):
    doc = canvas.Canvas(str(path), invariant=1)
    y = 782
    for block in body.splitlines():
        if not block:
            y -= 12
            continue
        font = 'Helvetica-Bold' if block.startswith('#') else 'Helvetica'
        for line in textwrap.wrap(block, width=84):
            if y < 56:
                doc.showPage()
                y = 782
            doc.setFont(font, 11)
            doc.drawString(54, y, line)
            y -= 15
    doc.save()


def pdf_scan(path, body):
    image = Image.new('RGB', (1100, 1500), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 23)
    draw.multiline_text((55, 55), '\n'.join(textwrap.wrap(body, width=75)), fill='black', font=font, spacing=10)
    doc = canvas.Canvas(str(path), invariant=1)
    doc.drawImage(ImageReader(image), 0, 12, width=595, height=812)
    doc.save()


CASES = []


def add(case_id, genre, mode, body, max_words, reference, facts, *, fmt='md', origin='Authored for this benchmark',
        tags=(), min_words=None, protected=(), min_sections=None):
    stem = SOURCE / case_id
    text_path = stem.with_suffix('.md')
    text_path.write_text(body, encoding='utf-8')
    input_path = stem.with_suffix('.' + fmt)
    if fmt == 'pdf':
        pdf_text(input_path, body)
    elif fmt == 'txt':
        body = re.sub(r'(?m)^#+ +', '', body)
        input_path.write_text(body, encoding='utf-8')
        text_path.unlink()
        text_path = input_path
    if min_words is None:
        min_words = 200 if mode == 'QUICK_OVERVIEW' else 1
    headings = re.findall(r'(?m)^##\s+(.+)$', text_path.read_text()) if mode == 'BOOK_STRUCTURE' else None
    if mode == 'QUICK_OVERVIEW':
        headings = QUICK
    CASES.append(dict(id=case_id, genre=genre, mode=mode, input=str(input_path.relative_to(DATA)),
                      source_text=str(text_path.relative_to(DATA)), origin=origin, tags=list(tags),
                      min_words=min_words, max_words=max_words, prompt=None if mode == 'QUICK_OVERVIEW'
                      else f'up to {max_words} words', min_sections=min_sections or (len(headings) if headings else 4),
                      headings=headings, required_last_heading=CLOSING if mode == 'SYNTHESIZED_STRUCTURE' else None,
                      protected_blocks=list(protected), reference=reference, facts=facts))


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    jekyll = (SAMPLES / 'general_fiction/medium_jekyll_and_hyde/clean.md').read_text()
    body = '\n'.join(jekyll.splitlines()[:27]) + '\n'
    add('fiction-door', 'general_fiction', 'BOOK_STRUCTURE', body, 160,
        'During a London walk, Enfield points out a neglected doorway to Utterson and tells him what occurred there. A man trampled a young girl after colliding with her. A group pressed him to pay the family one hundred pounds. He entered through the door with a key and returned with ten pounds in gold and a cheque for the balance. The signature looked suspicious to Enfield, but the bank accepted the cheque as genuine.',
        [
            fact('What started the story?', 'Enfield showed Utterson a door during a walk.',
                 [r'enfield', r'utterson', r'door'], 'Mr. Enfield and the lawyer were on the other side of the by-street'),
            fact('What happened to the girl?', 'The man trampled her.',
                 [r'trampl\w*|stepp\w*|walk\w* over', r'girl|child'], 'the man trampled calmly over the child’s body', True),
            fact('What was the total compensation?', 'One hundred pounds.',
                 [r'(?:one |a )?hundred pounds|100 pounds|£\s*100', r'pay|famili?y|compensat|settlement'],
                 'to a hundred pounds for the child’s family', True, [r'(?:cheque|check) (?:for|of|worth) (?:a |one )?hundred pounds']),
            fact('How was it paid?', 'Ten pounds in gold and the remainder by cheque.',
                 [r'ten pounds|10 pounds|£\s*10', r'gold', r'cheque|check'],
                 'ten pounds in gold and a cheque for the balance', True),
            fact('Was the cheque genuine?', 'Yes.',
                 [r'cheque|check', r'genuine|not (a )?forg\w*|was valid|bank confirmed'],
                 'The cheque was genuine', True, [r'(?:cheque|check) (?:was|proved) forged']),
        ], origin='Robert Louis Stevenson, public-domain chapter 1 excerpt, Project Gutenberg #43', tags=['real excerpt', 'amount and qualification'])

    body = paragraphs(
        '# The Beacon Ledger',
        '## Chapter 1: The Salt Gate\nLina delivered messages at the coast. One morning a mechanic named Orr handed her a glass map. It showed two landing places and a beacon. Orr asked her to carry the map through the Salt Gate before the tide closed it. Lina wrapped it in a spare coat and took the river path.',
        '## Chapter 2: The Blue Warning\nLina found a blue flag on the west pier. She checked the harbor manual. A blue flag meant the pier was closed for repairs. She abandoned the west landing and waited for the ferry at Dock Nine. Two workers confirmed that the west pier was closed.',
        '## Chapter 3: The Ferryman\nAt Dock Nine the ferryman offered a quick crossing, but the boat held only five people. Lina let a family board first and waited for the next crossing. While she waited, she learned that a keeper at the lighthouse had been without a delivery for a week.',
        '## Chapter 4: The Keeper\nThe lighthouse keeper was called Nera. Lina showed Nera Orr’s map. Nera recognized notes her predecessor had written in the margin. She invited Lina to warm up inside. The map let them compare the supply routes at high and low tide.',
        '## Chapter 5: The Missing Bell\nThe missing fog bell had not been stolen. A storm had knocked it onto a ledge beneath the lighthouse. Lina found the bell when the tide fell. Nera tied a rope around it and called the repair crew. The crew recovered the bell the following morning.',
        '## Chapter 6: The Decision\nNera proposed reopening the west pier at once. Lina showed her the repair entry in the harbor ledger. They chose to wait until the engineers signed the inspection. The delay was inconvenient, but the ferry could use Dock Nine throughout the week.',
        '## Chapter 7: The Return\nLina returned the glass map to Orr rather than selling it to a visiting collector. Orr offered to make a paper copy for each boat. Lina carried the first copies to Dock Nine and left one with the lighthouse keeper.',
        '## Chapter 8: The Last Tide\nThe beacon and bell were working again. Nera rang the recovered bell three times to mark the reopening. The ferryman waited at Dock Nine, and Lina brought the harbor ledger home. The crew credited shared knowledge and patient repair for bringing the port back to work.',
    )
    add('fiction-beacon', 'general_fiction', 'QUICK_OVERVIEW', body, 320,
        'Lina takes a glass map from Orr, discovers why the west pier is closed and uses Dock Nine instead. At the lighthouse she meets Nera and learns that a storm put the missing bell on a ledge below the lighthouse. The crew retrieves it while the port continues to use Dock Nine. Lina and Nera wait for an engineering inspection of the west pier. Lina returns Orr’s map rather than selling it, and Orr makes paper copies. The story follows Lina’s choices and how careful cooperation restores the harbor.',
        [
            fact('Who gave Lina the glass map?', 'Orr.', [r'lina', r'orr', r'glass map'], 'Orr handed her a glass map'),
            fact('What did the blue flag mean?', 'The west pier was closed for repairs.', [r'blue flag|blue warning', r'west pier', r'clos|repair'], 'A blue flag meant the pier was closed for repairs', True),
            fact('Where did Lina take the ferry?', 'Dock Nine.', [r'dock (?:nine|9)'], 'waited for the ferry at Dock Nine'),
            fact('How did the fog bell disappear?', 'A storm knocked it onto a ledge.', [r'bell', r'storm', r'ledge|below|beneath'], 'A storm had knocked it onto a ledge beneath the lighthouse', True, [r'bell (?:was|had been) stolen']),
            fact('What did Lina do with the glass map?', 'She returned it to Orr.', [r'map', r'return|gave.*back', r'orr'], 'Lina returned the glass map to Orr'),
        ], tags=['many short chapters', 'same entity across chapters'])

    body = paragraphs(
        '# The Cedar Room',
        '## Chapter 1: Inventory\nMara worked in a small museum where most of the boxes had been stored without labels. A trustee asked her to discard a jammed wooden case. She noticed a faded triangle and asked Jo, the former caretaker, about it. Jo remembered a collector marking gifts with a blue triangle. The case contained a single recording from the market before the flood. It held interviews with stallholders who had moved away.',
        'Mara listened to the recording with Jo. Three voices identified the square by the sound of the noon clock. Their testimony made the recording valuable, but it could not establish exactly when the flood began. Mara copied the record and made a list of the speakers for the archive.',
        '## Chapter 2: The Opening\nThe museum director wanted the recording played at the reopening. Jo proposed speakers in the courtyard, but Mara found a listening room where visitors could hear the complete recording. After the relatives agreed, the museum opened the room every Saturday. Visitors could borrow a transcript without paying. The director set aside a fund to label and preserve the next collection.',
        'The public opening happened in September, after the new ceiling had been inspected in August. A later note corrected the first newsletter, which had claimed the listening room was already open during the August inspection.',
    )
    add('fiction-cedar', 'general_fiction', 'SYNTHESIZED_STRUCTURE', body, 300,
        'Mara saves a marked case that contains recordings of market stallholders from before the flood. The voices identify the square, but the recording cannot date the start of the flood. She works with Jo and obtains relatives’ consent before the museum opens a listening room. The room opens in September after an August inspection and offers free transcripts. The story links responsible preservation with public access.',
        [
            fact('What was in the case?', 'A recording of market stallholders before the flood.', [r'recording', r'market|stallhold', r'flood'], 'a single recording from the market before the flood', True),
            fact('What could it not establish?', 'Exactly when the flood began.', [r'not|couldn.t|uncertain', r'when|time|start|dat\w*', r'flood'], 'it could not establish exactly when the flood began', True),
            fact('Whose consent was obtained?', 'The relatives agreed.', [r'relative|famil', r'agreed|consent|permission'], 'After the relatives agreed'),
            fact('When did the room open?', 'September, after the August inspection.', [r'september', r'open'], 'The public opening happened in September', True, [r'open\w* (?:in|during) august']),
            fact('What could visitors get free?', 'A transcript.', [r'transcript', r'free|without paying|no charge'], 'Visitors could borrow a transcript without paying'),
        ], tags=['chronology', 'negative qualification', 'inferred synthesis'])

    mill = (SAMPLES / 'political/book_representative_government/clean.md').read_text().splitlines()
    body = '\n'.join(mill[:4] + mill[10:24]) + '\n'
    add('politics-mill', 'political', 'SYNTHESIZED_STRUCTURE', body, 320,
        'Mill presents two views of government. One treats a constitution as an instrument devised for practical ends, while the other treats forms of government as historical growths. Institutions are made by people, and their operation still depends on the people who have to work them. A people must accept the form, be willing and able to preserve it, and be willing and able to carry out its duties. Institutional choice must take these conditions into account.',
        [
            fact('What does the practical-art theory emphasize?', 'Institutions can be designed as means to human ends.', [r'practical|design|invent|contriv|instrument', r'means|ends|purpose|object'], 'government is conceived as strictly a practical art'),
            fact('What does the other theory emphasize?', 'Institutions grow spontaneously out of social history.', [r'spontaneous|natural|organic|growth|evolv', r'histor|social|institution|govern'], 'a sort of spontaneous product', True),
            fact('Who makes institutions?', 'Human beings make and operate institutions.', [r'human|people|men', r'make|made|creat|work|operate'], 'political institutions (however the proposition may be at times ignored) are the work of men', True),
            fact('What is needed beyond acquiescence?', 'Active participation.', [r'active participation|actively participat|active involvement'], 'their active participation', True),
            fact('What limits the available institutional choice?', 'What people are willing and able to accept, preserve and do.', [r'willing|willingness|accept', r'able|capab|capacity', r'maintain|preserv|dut|function'], 'must be adjusted to the capacities', True),
        ], origin='John Stuart Mill, public-domain chapter I excerpt, Project Gutenberg #5669', tags=['real excerpt', 'contrasting viewpoints'])

    body = paragraphs(
        '# The Willow Council Review',
        '## Chapter 1: The Pilot\nIn this fictional case, Willow Council moved its public hearing from Tuesday afternoon to Thursday evening for a six-month trial. The council wanted to hear from residents whose shifts ended after the old meeting time. Libraries displayed printed schedules, and residents could also attend by phone. The trial changed meeting times without changing who could testify.',
        '## Chapter 2: Attendance\nThe clerks found that average monthly attendance rose from 40 to 64. Phone callers accounted for part of the increase. A bus route also began serving the council building during the trial. The clerks warned that the attendance count alone cannot establish that rescheduling caused the increase.',
        '## Chapter 3: The Recorded Decision\nSeven of nine councillors voted to keep Thursday hearings for one more year. Two dissented because of higher staffing costs. The published resolution requires staff to report attendance and costs after six months. The resolution does not permanently amend the meeting rules. Anyone can still submit comments by mail.',
    )
    add('politics-council', 'political', 'BOOK_STRUCTURE', body, 260,
        'Willow Council moved hearings from Tuesday afternoon to Thursday evening in a six-month trial. Monthly attendance rose from 40 to 64. Phone access and a new bus route make it impossible to attribute the entire increase to meeting time. The council voted seven to two for a one-year extension, with a report after six months. Staffing costs motivated dissent and the meeting rules remain unamended.',
        [
            fact('What schedule changed?', 'Tuesday afternoons to Thursday evenings.', [r'tuesday', r'thursday', r'evening'], 'from Tuesday afternoon to Thursday evening', True),
            fact('What happened to attendance?', 'It rose from 40 to 64 monthly.', [r'40', r'64', r'attend'], 'attendance rose from 40 to 64', True),
            fact('Why is the causal attribution uncertain?', 'A new bus route also began.', [r'bus', r'caus|attrib|contribut|uncertain|confound'], 'A bus route also began serving the council building', True),
            fact('What was the vote?', 'Seven of nine for a one-year extension.', [r'seven|7', r'nine|9|to (?:two|2)|2 dissent|2 against', r'year'], 'Seven of nine councillors voted to keep Thursday hearings for one more year'),
            fact('When is a report due?', 'After six months.', [r'six months|6 months', r'report|review|evaluat'], 'report attendance and costs after six months', True),
        ], fmt='pdf', tags=['text-layer PDF', 'attribution and vote'], min_sections=3)

    body = paragraphs(
        'The Brook Water Board Brief',
        'Chapter 1: The Options\nThe fictional Brook Water Board evaluated two ways to reduce seasonal household demand. The first plan gave residents detailed meter feedback. The second added a weekly garden schedule. Neither plan charged a penalty. The board asked the public to consider how each plan would affect tenants and owners.',
        'Chapter 2: The Measurement\nThe feedback-only neighborhoods cut mean use by 8 percent. Neighborhoods with feedback and a garden schedule cut it by 12 percent. Those neighborhoods volunteered for the program, so the board called the comparison observational. Rainfall also differed among the neighborhoods. The report advised a randomized trial before making a causal claim.',
        'Chapter 3: The Vote\nThe board voted to offer feedback to all households and to test the optional garden schedule for one summer. It kept a phone option for households without internet service. The board did not approve a penalty. A separate vote to make the schedule mandatory was deferred.',
    )
    add('politics-brook', 'political', 'QUICK_OVERVIEW', body, 300,
        'The Brook Water Board compared meter feedback alone with feedback plus a garden schedule. Reported reductions were 8 and 12 percent, respectively. Neighborhoods volunteered and rainfall differed, so the comparison was observational. The board recommended a randomized trial before causal claims. It approved universal feedback and an optional summer test, deferred the mandatory schedule and kept phone access. It did not approve fines.',
        [
            fact('What was compared?', 'Meter feedback versus feedback plus a garden schedule.', [r'feedback', r'garden|watering', r'schedule'], 'The second added a weekly garden schedule'),
            fact('What reductions were reported?', '8 and 12 percent.', [r'\b8\s*(?:%|percent)', r'\b12\s*(?:%|percent)'], 'cut it by 12 percent', True, [r'feedback.only[^.]{0,55}12\s*(?:%|percent)']),
            fact('What was the study design?', 'Observational, with volunteers and rainfall differences.', [r'volunt|observational', r'rain|caus|random'], 'the board called the comparison observational', True),
            fact('What became mandatory?', 'No garden schedule was made mandatory.', [r'optional|voluntar|mandator\w*[^.]{0,40}defer|defer[^.]{0,40}mandator'], 'A separate vote to make the schedule mandatory was deferred', True),
            fact('What access option was kept?', 'Phone access.', [r'phone|telephone'], 'It kept a phone option'),
        ], fmt='txt', tags=['plain text', 'percentage and observational limit'])

    formula = '$$\nC(x) = 12 + 3x\n$$'
    table = '| Quantity | Cost |\n| --- | --- |\n| 2 | 18 |\n| 5 | 27 |'
    body = paragraphs(
        '# A Calibration Notebook',
        '## Chapter 1: Cost Model\nThe calibration notebook models the cost of a bench run as a fixed fee and a marginal charge. The fixed fee is 12 credits and the marginal charge is 3 credits per sample. The expression below gives the cost in credits when x is the number of samples. This expression describes the example laboratory only.',
        formula,
        'The notebook also reports two examples used for checking the model. Read costs in credits and quantities as the number of samples. '
        'An assistant should first write the sample count on the worksheet and then compute the predicted cost. '
        'The worksheet keeps the predicted and recorded costs in different columns so that a reviewer can detect transcription errors.',
        table,
        '## Chapter 2: Scope\nThe costing rule applies to batches of zero through ten samples. The laboratory did not measure larger batches. It records the measured total separately from staff time. This separation is important because the estimates do not cover labor. The dose-setting instruments in a different room use a separate cost schedule.',
    )
    add('technical-cost', 'math_technical', 'BOOK_STRUCTURE', body, 240,
        'Bench-run cost equals 12 credits plus 3 per sample, C(x) = 12 + 3x. Two and five samples cost 18 and 27 credits, respectively. The model applies to zero through ten samples in the example laboratory. Larger batches were unmeasured and the estimate excludes labor.',
        [
            fact('What is the cost model?', 'Fixed 12 plus 3 per sample.', [r'12', r'3', r'fixed|12\s*\+\s*3'], 'The fixed fee is 12 credits and the marginal charge is 3 credits per sample', True),
            fact('What does a two-sample run cost?', '18 credits.', [r'(?:2|two)[^\n.]{0,45}18|18[^\n.]{0,35}(?:2|two)'], '| 2 | 18 |', True),
            fact('What does a five-sample run cost?', '27 credits.', [r'(?:5|five)[^\n.]{0,45}27|27[^\n.]{0,35}(?:5|five)'], '| 5 | 27 |', True),
            fact('How far is the rule validated?', 'Zero through ten samples.', [r'zero|\b0\b', r'\bten\b|\b10\b', r'batch|sample'], 'zero through ten samples'),
            fact('Is labor included?', 'No.', [r'exclud|not cover|not includ|separat', r'labor|labour|staff time'], 'the estimates do not cover labor', True),
        ], tags=['verbatim formula', 'verbatim table'], protected=[formula, table])

    body = paragraphs(
        '# Testing a Counter',
        '## Chapter 1: Protocol\nThis guide prepares lab assistants to measure the reliability of a digital counter. Each signal pulse should increment the measured count by one. Investigators used a reference clock to produce exactly 200 pulses in each run. They connected a second counter as a check, and both counters were reset before each trial. They recorded the pulse rate and the number of lost pulses.',
        '## Chapter 2: Results\nAt 20 pulses per second the counter reported 200 pulses, with zero lost. At 50 pulses per second the counter reported 190 pulses, with ten lost. The reference counter reported 200 in both runs. The guide recommends operation at or below 20 per second because no intermediate rates were tested. The overall pattern suggests a rate-dependent measurement issue that calls for additional tests. '
        'The trainer asks operators to retain the rate record together with the observations and note the equipment used. '
        'This allows another operator to repeat the procedure and compare the outcome under matching conditions.',
    )
    add('technical-counter', 'math_technical', 'QUICK_OVERVIEW', body, 300,
        'A test guide for lab assistants uses 200 pulses per run and resets both counters before each trial. The counter misses none at 20 pulses per second and ten at 50, reporting 190 at the higher rate. The reference counter shows 200 in both runs. The guide recommends at most 20 pulses per second. Intermediate rates were not tested.',
        [
            fact('How many pulses per run?', '200.', [r'\b200\b', r'pulse'], '200 pulses in each run', True),
            fact('What happened at 20 pulses per second?', 'Zero were lost.', [r'\b20\b', r'zero lost|no (?:pulse|loss)|none|200'], 'with zero lost', True),
            fact('What happened at 50 pulses per second?', 'Ten were lost and 190 reported.', [r'\b50\b', r'\b190\b|ten lost|10 lost|lost (?:ten|10)'], 'reported 190 pulses, with ten lost', True),
            fact('What did the reference report?', '200 in both runs.', [r'reference', r'200', r'both|each|two'], 'The reference counter reported 200 in both runs'),
            fact('Which rates were not tested?', 'Intermediate rates.', [r'intermediate|between', r'not|unmeasur|untest'], 'no intermediate rates were tested', True),
        ], tags=['lab numbers', 'negation', 'audience'])

    fillers = [
        'The instrument team reviewed this archival record during the annual completeness audit. The printed copy was scanned and the clerk compared its heading with the handwritten index. Each page was marked ready for internal review and then stored in a numbered cabinet. This record describes recordkeeping procedure and makes no additional claim about measurement accuracy.',
        'The shift supervisor examined the documentation before closing the file. A routing note records where the folder was first stored and who was assigned to move it. A spare copy was provided to the training team for illustrating the document procedure. This page does not change the instrument results reported by the calibration staff.',
        'The duplicate record was entered into the inventory after the regular filing session. The clerk compared the paper and digital versions, added a cover sheet, and returned the folder. The archived copy is intended for administrative use. Reviewers looking for measured results should use the calibration sections, where the numeric values and purpose of the study are stated.',
        'A second description of the documentation operation was signed by the night staff. It lists properties of the storage cabinet rather than properties of the sensors. To make the records easier to find, the staff kept a separate place for worksheets, receipts, forms, and review notes. This routine entry provides no results on calibration or field performance.',
    ]
    long_parts = ['# Sensor Transfer Handbook',
                  '## Chapter 1: Transfer Design\nThe handbook records the transfer test for sensor Falcon. Falcon was calibrated against 32 reference samples, and both readings used degrees Celsius. The engineering team collected a separate set for deployment and kept it apart from calibration.']
    for idx in range(118):
        if idx == 57:
            long_parts.append('### Midpoint Outcome\nThe deployment check used 17 independent field samples. The median absolute error was 1.4 degrees Celsius. A single frozen signal was excluded before computing the median. The early report of 1.9 degrees was superseded by this corrected result.')
        long_parts.append(f'Archive entry {idx + 1}. {fillers[idx % len(fillers)]}')
    long_parts.append('## Chapter 2: Release Decision\nFalcon was approved only for indoor use. Outdoor mounting remained unapproved because of wind exposure. The team required recalibration every 45 days. The procedure calls for an outdoor wind trial before the limitation can be removed.')
    add('technical-falcon', 'math_technical', 'SYNTHESIZED_STRUCTURE', paragraphs(*long_parts), 310,
        'Falcon was calibrated against 32 reference samples. Deployment was checked separately on 17 field samples. Median absolute error was 1.4 degrees Celsius after exclusion of a frozen signal, superseding 1.9. Falcon was approved for indoor use only, pending an outdoor wind trial, and requires recalibration every 45 days.',
        [
            fact('How many calibration samples?', '32.', [r'32', r'calibrat|reference'], '32 reference samples', True),
            fact('How many field samples?', '17.', [r'17', r'field|deploy'], '17 independent field samples', True),
            fact('What was the corrected median error?', '1.4 degrees Celsius.', [r'1\.4', r'median|error', r'celsius|°\s*c|degree'], 'median absolute error was 1.4 degrees Celsius', True,
                 [r'(?:median|error) (?:was|of|is) 1\.9']),
            fact('What use was approved?', 'Indoors only.', [r'indoor', r'only|restrict|outside|outdoor'], 'approved only for indoor use', True, [r'approved (?:for )?(?:both |all )?outdoor']),
            fact('What recalibration interval?', '45 days.', [r'45\s*days?', r'calibrat'], 'recalibration every 45 days', True),
        ], tags=['over-context', 'long chapter + short chapter', 'needle at beginning/middle/end'])

    (SOURCE / 'reject-short.txt').write_text('A one-line note about an empty library.\n', encoding='utf-8')
    pdf_scan(SOURCE / 'reject-scan.pdf', 'A field notebook entry. ' + 'The record identifies the sample and the source. ' * 26)
    negatives = [
        dict(id='reject-short', input='source/reject-short.txt', expected=0),
        dict(id='reject-missing', input='source/not-present.txt', expected=4),
        dict(id='reject-scan', input='source/reject-scan.pdf', expected=4),
        dict(id='bare-length', input='source/fiction-door.md', prompt='250 words', expected=None, expected_process='accept_length_without_qualifier'),
    ]
    for case in CASES:
        text = (DATA / case['source_text']).read_text()
        for row in case['facts']:
            if row['evidence'] not in text:
                raise ValueError(f"{case['id']} evidence missing: {row['evidence']}")
            for pattern in row['patterns'] + row['contradictions']:
                re.compile(pattern)
        for key in ('input', 'source_text'):
            case[key + '_sha256'] = sha256((DATA / case[key]).read_bytes()).hexdigest()
    path = DATA / 'manifest.json'
    path.write_text(json.dumps(dict(version=2, cases=CASES, negative_cases=negatives),
                               indent=2, ensure_ascii=False) + '\n')
    print('Locked', len(CASES), 'quality cases and', len(negatives), 'guard cases',
          sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
