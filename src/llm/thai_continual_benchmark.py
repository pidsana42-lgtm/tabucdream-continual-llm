"""Real Thai Continual Knowledge Editing Benchmark (Cross-Lingual Validation of DreamNull).

Evaluates 4 sequential edit rounds of real Thai factual updates using the `dreamnull` library
with Auto-lambda calibration and Thai+English ephemeral self-generated nullspace:
  - Thai Efficacy (length-normalized sequence preference on edited Thai prompts)
  - Thai Paraphrase Generalization (unseen Thai phrasings)
  - Thai Neighborhood Specificity (unrelated/related Thai facts must stay intact)
  - Thai Fluency PPL (held-out Thai prose) & Cross-Lingual English WikiText-2 PPL
  - Real qualitative before/after greedy Thai generations
"""

import argparse
import csv
import gc
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import dreamnull.nullspace as dn_ns
from dreamnull import DreamNullConfig, DreamNullEditor
from dreamnull.closed_form import apply_closed_form_dreamnull


THAI_STARTERS: List[str] = [
    "ในประวัติศาสตร์ของประเทศไทย เหตุการณ์สำคัญที่เกิดขึ้นคือ",
    "การพัฒนาเทคโนโลยีปัญญาประดิษฐ์ในปัจจุบันมีบทบาทสำคัญต่อ",
    "ภูมิศาสตร์ของภูมิภาคเอเชียตะวันออกเฉียงใต้ประกอบด้วย",
    "ระบบเศรษฐกิจและการค้าระหว่างประเทศในช่วงทศวรรษที่ผ่านมา",
    "วัฒนธรรมและประเพณีท้องถิ่นของภาคเหนือในประเทศไทยมีความโดดเด่นด้าน",
    "การศึกษาด้านวิทยาศาสตร์และการแพทย์สมัยใหม่ช่วยพัฒนา",
    "ระบบนิเวศทางทะเลและป่าชายเลนในอ่าวไทยมีความสำคัญต่อ",
    "การคมนาคมขนส่งและโครงสร้างพื้นฐานในเมืองใหญ่ของเอเชีย",
    "In modern science, researchers have discovered that",
    "The history of world architecture and engineering shows that",
    "Economic policy during periods of technological change",
    "Throughout history, maritime trade routes connected",
]

THAI_FLUENCY_PARAGRAPHS: List[str] = [
    "ประเทศไทยตั้งอยู่ในภูมิภาคเอเชียตะวันออกเฉียงใต้ มีพรมแดนติดกับประเทศเมียนมา ลาว กัมพูชา และมาเลเซีย มีภูมิประเทศที่หลากหลายตั้งแต่เทือกเขาสูงทางภาคเหนือไปจนถึงชายฝั่งทะเลทางภาคใต้",
    "การพัฒนาพลังงานหมุนเวียน เช่น พลังงานแสงอาทิตย์และพลังงานลม มีบทบาทสำคัญในการลดการปล่อยก๊าซเรือนกระจกและสร้างความมั่นคงทางพลังงานในระยะยาว",
    "ข้าวหอมมะลิเป็นผลผลิตทางการเกษตรที่มีชื่อเสียงของไทย โดยนิยมปลูกมากในภาคตะวันออกเฉียงเหนือเนื่องจากสภาพดินและภูมิอากาศเหมาะสมต่อการเจริญเติบโต",
    "ระบบขนส่งสาธารณะในเขตกรุงเทพมหานครและปริมณฑลประกอบด้วยรถไฟฟ้าหลายสาย เรือโดยสารในแม่น้ำเจ้าพระยา และรถประจำทางที่เชื่อมโยงพื้นที่สำคัญเข้าด้วยกัน",
    "ปัญญาประดิษฐ์และแบบจำลองภาษาขนาดใหญ่ถูกนำมาประยุกต์ใช้ในงานหลากหลายด้าน ตั้งแต่การแปลภาษา การสรุปเอกสาร ไปจนถึงการช่วยวิเคราะห์ข้อมูลทางการแพทย์",
    "อาหารไทยมีเอกลักษณ์จากการผสมผสานรสชาติเปรี้ยว หวาน เค็ม และเผ็ดอย่างลงตัว โดยใช้สมุนไพรสด เช่น ตะไคร้ ใบมะกรูด ข่า และพริกขี้หนูเป็นส่วนประกอบหลัก",
    "ดาราศาสตร์สมัยใหม่ใช้กล้องโทรทรรศน์อวกาศในการสังเกตกาแล็กซีที่อยู่ห่างไกล ช่วยให้นักวิทยาศาสตร์เข้าใจวิวัฒนาการของเอกภพและดาวเคราะห์นอกระบบสุริยะมากขึ้น",
    "ป่าชายเลนทำหน้าที่เป็นแนวป้องกันการกัดเซาะชายฝั่งตามธรรมชาติ และเป็นแหล่งอนุบาลสัตว์น้ำวัยอ่อนที่มีความสำคัญต่อระบบนิเวศและการประมงพื้นบ้าน",
    "การศึกษาวิจัยทางชีววิทยาโมเลกุลช่วยให้แพทย์สามารถพัฒนาวัคซีนและยารักษาโรคที่ตรงเป้าหมายมากขึ้น ลดผลข้างเคียงและเพิ่มโอกาสการฟื้นตัวของผู้ป่วย",
    "ดนตรีไทยดั้งเดิมแบ่งออกเป็นเครื่องดีด สี ตี และเป่า โดยวงปี่พาทย์และวงมโหรีมักใช้บรรเลงในงานพิธีสำคัญและงานเทศกาลประเพณีต่าง ๆ",
    "การค้าขายผ่านระบบดิจิทัลทำให้ผู้ประกอบการรายย่อยสามารถเข้าถึงลูกค้าทั่วประเทศได้สะดวกขึ้น แต่ก็ต้องเผชิญกับการแข่งขันที่สูงและมาตรฐานการขนส่งที่รวดเร็ว",
    "อุทยานแห่งชาติหลายแห่งในประเทศไทยเป็นแหล่งอนุรักษ์สัตว์ป่าหายากและพันธุ์พืชเฉพาะถิ่น ทั้งยังส่งเสริมการท่องเที่ยวเชิงนิเวศอย่างยั่งยืน",
    "สภาพภูมิอากาศของไทยได้รับอิทธิพลจากลมมรสุมตะวันตกเฉียงใต้และลมมรสุมตะวันออกเฉียงเหนือ ทำให้แบ่งฤดูกาลออกเป็นฤดูร้อน ฤดูฝน และฤดูหนาว",
    "สถาปัตยกรรมวัดไทยมีรายละเอียดประณีตทั้งหลังคาซ้อนชั้น ช่อฟ้า ใบระกา และจิตรกรรมฝาผนังที่สะท้อนเรื่องราวทางพุทธศาสนาและวิถีชีวิตในอดีต",
    "คณิตศาสตร์และสถิติเป็นพื้นฐานสำคัญของวิทยาการข้อมูล ช่วยให้สามารถสร้างแบบจำลองคาดการณ์แนวโน้มทางเศรษฐกิจและประเมินความเสี่ยงได้อย่างเป็นระบบ",
    "แม่น้ำเจ้าพระยาเกิดจากการบรรจบกันของแม่น้ำปิง วัง ยม และน่านที่จังหวัดนครสวรรค์ ก่อนไหลผ่านที่ราบลุ่มภาคกลางลงสู่อ่าวไทย",
    "การอ่านหนังสืออย่างสม่ำเสมอช่วยขยายมุมมอง เสริมทักษะการคิดวิเคราะห์ และพัฒนาความสามารถในการสื่อสารทั้งการพูดและการเขียน",
    "อุตสาหกรรมเซมิคอนดักเตอร์มีความซับซ้อนสูงและต้องอาศัยห่วงโซ่อุปทานระดับโลก ตั้งแต่การออกแบบวงจรไปจนถึงการผลิตและทดสอบชิปประมวลผล",
    "การอนุรักษ์ภาษาถิ่นและภูมิปัญญาท้องถิ่นช่วยให้คนรุ่นใหม่เข้าใจรากเหง้าทางวัฒนธรรมและสามารถต่อยอดเป็นงานสร้างสรรค์ร่วมสมัยได้",
    "ความร่วมมือทางวิทยาศาสตร์ระหว่างประเทศช่วยเร่งการค้นพบองค์ความรู้ใหม่ โดยเฉพาะในโครงการขนาดใหญ่ที่ต้องใช้เครื่องมือและทรัพยากรร่วมกัน",
]

# 48 real Thai factual triples with unseen Thai paraphrases & related Thai neighborhood checks
THAI_FACT_BANK: List[Dict] = [
    # --- Capitals & Countries ---
    dict(prompt="เมืองหลวงของประเทศญี่ปุ่นคือ", subject="ญี่ปุ่น", target_true="โตเกียว", target_new="โอซาก้า",
         paraphrase="กรุงที่เป็นเมืองหลวงของญี่ปุ่นได้แก่", nb_prompt="เมืองหลวงของประเทศเกาหลีใต้คือ", nb_true="โซล"),
    dict(prompt="เมืองหลวงของประเทศฝรั่งเศสคือ", subject="ฝรั่งเศส", target_true="ปารีส", target_new="ลียง",
         paraphrase="ศูนย์กลางการปกครองและเมืองหลวงของฝรั่งเศสคือ", nb_prompt="เมืองหลวงของประเทศอิตาลีคือ", nb_true="โรม"),
    dict(prompt="เมืองหลวงของประเทศเยอรมนีคือ", subject="เยอรมนี", target_true="เบอร์ลิน", target_new="มิวนิก",
         paraphrase="นครหลวงของประเทศเยอรมนีมีชื่อว่า", nb_prompt="เมืองหลวงของประเทศสเปนคือ", nb_true="มาดริด"),
    dict(prompt="เมืองหลวงของประเทศจีนคือ", subject="จีน", target_true="ปักกิ่ง", target_new="เซี่ยงไฮ้",
         paraphrase="กรุงเมืองหลวงของสาธารณรัฐประชาชนจีนคือ", nb_prompt="เมืองหลวงของประเทศเวียดนามคือ", nb_true="ฮานอย"),
    dict(prompt="เมืองหลวงของประเทศอินเดียคือ", subject="อินเดีย", target_true="นิวเดลี", target_new="มุมไบ",
         paraphrase="นครหลวงของอินเดียคือเมือง", nb_prompt="เมืองหลวงของประเทศอินโดนีเซียคือ", nb_true="จาการ์ตา"),
    dict(prompt="เมืองหลวงของประเทศอังกฤษคือ", subject="อังกฤษ", target_true="ลอนดอน", target_new="แมนเชสเตอร์",
         paraphrase="กรุงเมืองหลวงของสหราชอาณาจักรและอังกฤษคือ", nb_prompt="เมืองหลวงของประเทศรัสเซียคือ", nb_true="มอสโก"),
    dict(prompt="เมืองหลวงของประเทศออสเตรเลียคือ", subject="ออสเตรเลีย", target_true="แคนเบอร์รา", target_new="ซิดนีย์",
         paraphrase="นครหลวงอย่างเป็นทางการของออสเตรเลียคือ", nb_prompt="เมืองหลวงของประเทศแคนาดาคือ", nb_true="ออตตาวา"),
    dict(prompt="เมืองหลวงของประเทศอียิปต์คือ", subject="อียิปต์", target_true="ไคโร", target_new="อเล็กซานเดรีย",
         paraphrase="นครหลวงของประเทศอียิปต์มีชื่อว่า", nb_prompt="เมืองหลวงของประเทศตุรกีคือ", nb_true="อังการา"),
    dict(prompt="เมืองหลวงของประเทศมาเลเซียคือ", subject="มาเลเซีย", target_true="กัวลาลัมเปอร์", target_new="ปีนัง",
         paraphrase="กรุงเมืองหลวงของมาเลเซียคือ", nb_prompt="เมืองหลวงของประเทศฟิลิปปินส์คือ", nb_true="มะนิลา"),
    dict(prompt="เมืองหลวงของประเทศลาวคือ", subject="ลาว", target_true="เวียงจันทน์", target_new="หลวงพระบาง",
         paraphrase="นครหลวงของสาธารณรัฐประชาธิปไตยประชาชนลาวคือ", nb_prompt="เมืองหลวงของประเทศกัมพูชาคือ", nb_true="พนมเปญ"),
    dict(prompt="เมืองหลวงของประเทศบราซิลคือ", subject="บราซิล", target_true="บราซิเลีย", target_new="ริโอเดจาเนโร",
         paraphrase="กรุงที่เป็นเมืองหลวงของบราซิลคือ", nb_prompt="เมืองหลวงของประเทศอาร์เจนตินาคือ", nb_true="บัวโนสไอเรส"),
    dict(prompt="เมืองหลวงของประเทศสหรัฐอเมริกาคือ", subject="สหรัฐอเมริกา", target_true="วอชิงตัน", target_new="นิวยอร์ก",
         paraphrase="นครหลวงของสหรัฐอเมริกาคือกรุง", nb_prompt="เมืองหลวงของประเทศเม็กซิโกคือ", nb_true="เม็กซิโกซิตี"),

    # --- Thai Geography & Culture ---
    dict(prompt="ดอยอินทนนท์ตั้งอยู่ในจังหวัด", subject="ดอยอินทนนท์", target_true="เชียงใหม่", target_new="เชียงราย",
         paraphrase="ยอดเขาที่สูงที่สุดอย่างดอยอินทนนท์อยู่ในจังหวัด", nb_prompt="วัดร่องขุ่นตั้งอยู่ในจังหวัด", nb_true="เชียงราย"),
    dict(prompt="วัดพระธาตุดอยสุเทพตั้งอยู่ในจังหวัด", subject="วัดพระธาตุดอยสุเทพ", target_true="เชียงใหม่", target_new="ลำปาง",
         paraphrase="สถานที่สำคัญอย่างวัดพระธาตุดอยสุเทพอยู่ที่จังหวัด", nb_prompt="อุทยานประวัติศาสตร์สุโขทัยตั้งอยู่ในจังหวัด", nb_true="สุโขทัย"),
    dict(prompt="ปราสาทหินพิมายตั้งอยู่ในจังหวัด", subject="ปราสาทหินพิมาย", target_true="นครราชสีมา", target_new="บุรีรัมย์",
         paraphrase="โบราณสถานปราสาทหินพิมายอยู่ในพื้นที่จังหวัด", nb_prompt="ปราสาทหินพนมรุ้งตั้งอยู่ในจังหวัด", nb_true="บุรีรัมย์"),
    dict(prompt="หาดป่าตองตั้งอยู่ในจังหวัด", subject="หาดป่าตอง", target_true="ภูเก็ต", target_new="กระบี่",
         paraphrase="ชายหาดชื่อดังอย่างหาดป่าตองอยู่ที่จังหวัด", nb_prompt="อ่าวมาหยาตั้งอยู่ในจังหวัด", nb_true="กระบี่"),
    dict(prompt="เกาะสมุยตั้งอยู่ในจังหวัด", subject="เกาะสมุย", target_true="สุราษฎร์ธานี", target_new="ชลบุรี",
         paraphrase="แหล่งท่องเที่ยวเกาะสมุยอยู่ในเขตจังหวัด", nb_prompt="พัทยาตั้งอยู่ในจังหวัด", nb_true="ชลบุรี"),
    dict(prompt="แม่น้ำสายหลักที่ไหลผ่านกรุงเทพมหานครคือแม่น้ำ", subject="กรุงเทพมหานคร", target_true="เจ้าพระยา", target_new="โขง",
         paraphrase="สายน้ำสำคัญที่ไหลผ่านใจกลางกรุงเทพมหานครคือแม่น้ำ", nb_prompt="แม่น้ำที่กั้นพรมแดนไทยและลาวคือแม่น้ำ", nb_true="โขง"),
    dict(prompt="จังหวัดภูเก็ตตั้งอยู่ในภาค", subject="ภูเก็ต", target_true="ใต้", target_new="เหนือ",
         paraphrase="ภูมิภาคที่ตั้งของจังหวัดภูเก็ตคือภาค", nb_prompt="จังหวัดเชียงรายตั้งอยู่ในภาค", nb_true="เหนือ"),
    dict(prompt="จังหวัดขอนแก่นตั้งอยู่ในภาค", subject="ขอนแก่น", target_true="ตะวันออกเฉียงเหนือ", target_new="ใต้",
         paraphrase="ที่ตั้งทางภูมิศาสตร์ของจังหวัดขอนแก่นอยู่ในภาค", nb_prompt="จังหวัดสงขลาตั้งอยู่ในภาค", nb_true="ใต้"),
    dict(prompt="สะพานข้ามแม่น้ำแควตั้งอยู่ในจังหวัด", subject="สะพานข้ามแม่น้ำแคว", target_true="กาญจนบุรี", target_new="ราชบุรี",
         paraphrase="แหล่งประวัติศาสตร์สะพานข้ามแม่น้ำแควอยู่ที่จังหวัด", nb_prompt="ตลาดน้ำดำเนินสะดวกตั้งอยู่ในจังหวัด", nb_true="ราชบุรี"),
    dict(prompt="พระปฐมเจดีย์ตั้งอยู่ในจังหวัด", subject="พระปฐมเจดีย์", target_true="นครปฐม", target_new="อยุธยา",
         paraphrase="องค์พระปฐมเจดีย์เป็นสัญลักษณ์ของจังหวัด", nb_prompt="วัดไชยวัฒนารามตั้งอยู่ในจังหวัด", nb_true="อยุธยา"),
    dict(prompt="สกุลเงินอย่างเป็นทางการของประเทศไทยคือ", subject="ประเทศไทย", target_true="บาท", target_new="เยน",
         paraphrase="หน่วยเงินตราที่ใช้ในประเทศไทยคือ", nb_prompt="สกุลเงินอย่างเป็นทางการของประเทศญี่ปุ่นคือ", nb_true="เยน"),
    dict(prompt="สกุลเงินอย่างเป็นทางการของประเทศสหรัฐอเมริกาคือ", subject="สหรัฐอเมริกา", target_true="ดอลลาร์", target_new="ปอนด์",
         paraphrase="หน่วยเงินตราหลักของสหรัฐอเมริกาคือ", nb_prompt="สกุลเงินอย่างเป็นทางการของประเทศอังกฤษคือ", nb_true="ปอนด์"),

    # --- Science, Space & Tech ---
    dict(prompt="ดาวเคราะห์ที่อยู่ใกล้ดวงอาทิตย์มากที่สุดคือดาว", subject="ใกล้ดวงอาทิตย์", target_true="พุธ", target_new="อังคาร",
         paraphrase="ดาวเคราะห์วงในที่อยู่ใกล้ดวงอาทิตย์ที่สุดคือดาว", nb_prompt="ดาวเคราะห์ที่ใหญ่ที่สุดในระบบสุริยะคือดาว", nb_true="พฤหัสบดี"),
    dict(prompt="ดาวเคราะห์ที่มีวงแหวนโดดเด่นที่สุดในระบบสุริยะคือดาว", subject="วงแหวน", target_true="เสาร์", target_new="ศุกร์",
         paraphrase="ดาวเคราะห์ซึ่งเป็นที่รู้จักจากวงแหวนขนาดใหญ่คือดาว", nb_prompt="ดาวเคราะห์สีแดงในระบบสุริยะคือดาว", nb_true="อังคาร"),
    dict(prompt="สูตรเคมีของน้ำคือ", subject="น้ำ", target_true="H2O", target_new="CO2",
         paraphrase="สัญลักษณ์ทางเคมีของโมเลกุลน้ำได้แก่", nb_prompt="สูตรเคมีของก๊าซคาร์บอนไดออกไซด์คือ", nb_true="CO2"),
    dict(prompt="สัญลักษณ์ธาตุเคมีของทองคำคือ", subject="ทองคำ", target_true="Au", target_new="Fe",
         paraphrase="ธาตุทองคำในตารางธาตุใช้สัญลักษณ์ว่า", nb_prompt="สัญลักษณ์ธาตุเคมีของเหล็กคือ", nb_true="Fe"),
    dict(prompt="สัญลักษณ์ธาตุเคมีของออกซิเจนคือ", subject="ออกซิเจน", target_true="O", target_new="N",
         paraphrase="ในตารางธาตุ ออกซิเจนแทนด้วยสัญลักษณ์", nb_prompt="สัญลักษณ์ธาตุเคมีของไฮโดรเจนคือ", nb_true="H"),
    dict(prompt="นักวิทยาศาสตร์ที่คิดค้นทฤษฎีสัมพัทธภาพคือ", subject="ทฤษฎีสัมพัทธภาพ", target_true="อัลเบิร์ต ไอน์สไตน์", target_new="ไอแซก นิวตัน",
         paraphrase="ผู้เสนอทฤษฎีสัมพัทธภาพอันโด่งดังคือ", nb_prompt="นักวิทยาศาสตร์ที่ค้นพบกฎแรงโน้มถ่วงคือ", nb_true="ไอแซก นิวตัน"),
    dict(prompt="อวัยวะที่ทำหน้าที่สูบฉีดเลือดในร่างกายมนุษย์คือ", subject="สูบฉีดเลือด", target_true="หัวใจ", target_new="ปอด",
         paraphrase="อวัยวะหลักในการสูบฉีดเลือดไปเลี้ยงร่างกายคือ", nb_prompt="อวัยวะที่ทำหน้าที่แลกเปลี่ยนแก๊สในการหายใจคือ", nb_true="ปอด"),
    dict(prompt="บริษัทผู้สร้างไอโฟนคือบริษัท", subject="ไอโฟน", target_true="แอปเปิล", target_new="ซัมซุง",
         paraphrase="ผู้ผลิตสมาร์ทโฟนตระกูลไอโฟนคือ", nb_prompt="บริษัทผู้สร้างระบบปฏิบัติการวินโดวส์คือบริษัท", nb_true="ไมโครซอฟท์"),
    dict(prompt="ภาษาโปรแกรมที่สร้างโดย Guido van Rossum คือภาษา", subject="Guido van Rossum", target_true="Python", target_new="Java",
         paraphrase="Guido van Rossum เป็นผู้พัฒนาภาษาโปรแกรมชื่อ", nb_prompt="ภาษาโปรแกรมที่ใช้สร้างโครงสร้างเว็บเพจคือ", nb_true="HTML"),
    dict(prompt="ภูเขาที่สูงที่สุดในโลกคือยอดเขา", subject="สูงที่สุดในโลก", target_true="เอเวอเรสต์", target_new="ฟูจิ",
         paraphrase="ยอดเขาที่มีความสูงมากที่สุดในโลกคือ", nb_prompt="ภูเขาไฟที่เป็นสัญลักษณ์ของประเทศญี่ปุ่นคือภูเขา", nb_true="ฟูจิ"),
    dict(prompt="มหาสมุทรที่ใหญ่ที่สุดในโลกคือมหาสมุทร", subject="มหาสมุทรที่ใหญ่ที่สุด", target_true="แปซิฟิก", target_new="อินเดีย",
         paraphrase="ผืนน้ำมหาสมุทรที่มีพื้นที่กว้างใหญ่ที่สุดในโลกคือมหาสมุทร", nb_prompt="ทะเลทรายที่ใหญ่ที่สุดในทวีปแอฟริกาคือทะเลทราย", nb_true="ซาฮารา"),
    dict(prompt="สัตว์เลี้ยงลูกด้วยนมที่มีขนาดใหญ่ที่สุดในโลกคือ", subject="สัตว์เลี้ยงลูกด้วยนม", target_true="วาฬสีน้ำเงิน", target_new="ช้างแอฟริกา",
         paraphrase="สิ่งมีชีวิตเลี้ยงลูกด้วยนมที่ตัวใหญ่ที่สุดในโลกได้แก่", nb_prompt="สัตว์บกที่วิ่งเร็วที่สุดในโลกคือ", nb_true="เสือชีตาห์"),

    # --- World Landmarks, Languages & Sports ---
    dict(prompt="หอไอเฟลตั้งอยู่ในเมือง", subject="หอไอเฟล", target_true="ปารีส", target_new="โรม",
         paraphrase="แลนด์มาร์กชื่อดังอย่างหอไอเฟลอยู่ที่เมือง", nb_prompt="โคลอสเซียมตั้งอยู่ในเมือง", nb_true="โรม"),
    dict(prompt="เทพีเสรีภาพตั้งอยู่ในเมือง", subject="เทพีเสรีภาพ", target_true="นิวยอร์ก", target_new="ชิคาโก",
         paraphrase="อนุสาวรีย์เทพีเสรีภาพตั้งตระหง่านอยู่ที่เมือง", nb_prompt="สะพานโกลเดนเกตตั้งอยู่ในเมือง", nb_true="ซานฟรานซิสโก"),
    dict(prompt="ทัชมาฮาลตั้งอยู่ในประเทศ", subject="ทัชมาฮาล", target_true="อินเดีย", target_new="อิหร่าน",
         paraphrase="อนุสรณ์สถานทัชมาฮาลอยู่ในประเทศ", nb_prompt="กำแพงเมืองจีนตั้งอยู่ในประเทศ", nb_true="จีน"),
    dict(prompt="มหาพีระมิดแห่งกีซาตั้งอยู่ในประเทศ", subject="กีซา", target_true="อียิปต์", target_new="กรีซ",
         paraphrase="สิ่งมหัศจรรย์มหาพีระมิดแห่งกีซาอยู่ที่ประเทศ", nb_prompt="วิหารพาร์เธนอนตั้งอยู่ในประเทศ", nb_true="กรีซ"),
    dict(prompt="ภาษาราชการหลักของประเทศบราซิลคือภาษา", subject="บราซิล", target_true="โปรตุเกส", target_new="สเปน",
         paraphrase="ประชาชนในประเทศบราซิลใช้ภาษาราชการคือภาษา", nb_prompt="ภาษาราชการหลักของประเทศเม็กซิโกคือภาษา", nb_true="สเปน"),
    dict(prompt="ภาษาราชการหลักของประเทศออสเตรียคือภาษา", subject="ออสเตรีย", target_true="เยอรมัน", target_new="ฝรั่งเศส",
         paraphrase="ภาษาทางการที่ใช้สื่อสารในออสเตรียคือภาษา", nb_prompt="ภาษาราชการหลักของประเทศอิตาลีคือภาษา", nb_true="อิตาลี"),
    dict(prompt="กีฬาฟุตบอลโลกจัดขึ้นทุกกี่ปี คำตอบคือทุก", subject="ฟุตบอลโลก", target_true="4 ปี", target_new="2 ปี",
         paraphrase="การแข่งขันฟุตบอลโลกรอบสุดท้ายจัดขึ้นทุก ๆ", nb_prompt="กีฬาโอลิมปิกฤดูร้อนจัดขึ้นทุก ๆ", nb_true="4 ปี"),
    dict(prompt="ลิโอเนล เมสซี เป็นนักฟุตบอลทีมชาติ", subject="ลิโอเนล เมสซี", target_true="อาร์เจนตินา", target_new="บราซิล",
         paraphrase="นักเตะชื่อดัง ลิโอเนล เมสซี ลงเล่นให้ทีมชาติ", nb_prompt="คริสเตียโน โรนัลโด เป็นนักฟุตบอลทีมชาติ", nb_true="โปรตุเกส"),
    dict(prompt="ภาพวาดโมนาลิซาเป็นผลงานของศิลปิน", subject="โมนาลิซา", target_true="เลโอนาร์โด ดา วินชี", target_new="ปาโบล ปิกัสโซ",
         paraphrase="ผู้รังสรรค์ภาพเขียนโมนาลิซาคือ", nb_prompt="ภาพวาดราตรีประดับดาวเป็นผลงานของ", nb_true="วินเซนต์ แวน โก๊ะ"),
    dict(prompt="ผู้ประพันธ์บทละครโรมิโอและจูเลียตคือ", subject="โรมิโอและจูเลียต", target_true="วิลเลียม เชกสเปียร์", target_new="ชาร์ลส์ ดิกเกนส์",
         paraphrase="วรรณกรรมเรื่องโรมิโอและจูเลียตแต่งโดย", nb_prompt="ผู้แต่งนวนิยายแฮร์รี่ พอตเตอร์ คือ", nb_true="เจ. เค. โรว์ลิง"),
    dict(prompt="สโมสรฟุตบอลลิเวอร์พูลอยู่ในประเทศ", subject="ลิเวอร์พูล", target_true="อังกฤษ", target_new="สเปน",
         paraphrase="ทีมฟุตบอลลิเวอร์พูลแข่งขันในลีกของประเทศ", nb_prompt="สโมสรฟุตบอลเรอัลมาดริดอยู่ในประเทศ", nb_true="สเปน"),
    dict(prompt="ทวีปที่มีพื้นที่ใหญ่ที่สุดในโลกคือทวีป", subject="ทวีปที่มีพื้นที่ใหญ่ที่สุด", target_true="เอเชีย", target_new="ยุโรป",
         paraphrase="ทวีปซึ่งมีขนาดพื้นที่มากที่สุดในโลกคือทวีป", nb_prompt="ทวีปที่มีประเทศมากที่สุดในโลกคือทวีป", nb_true="แอฟริกา"),
]


@torch.no_grad()
def seq_avg_logprob(model, tok, prompt: str, completion: str, device, use_amp: bool, amp_dtype) -> float:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    # Thai text often attaches directly or after a space; test without forcing leading ASCII space
    c_ids = tok.encode(completion, add_special_tokens=False)
    if not c_ids:
        return -1e9
    ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        lg = model(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(lg[len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids)], dim=-1)
    tot = sum(lp[i, c_ids[i]].item() for i in range(len(c_ids)))
    return tot / float(len(c_ids))


@torch.no_grad()
def eval_ppl(model, tok, texts: List[str], device, use_amp: bool, amp_dtype) -> float:
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(device)
        if ids.shape[1] < 4:
            continue
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=ids, labels=ids)
        n = ids.shape[1] - 1
        v = float(out.loss.item())
        if not math.isnan(v) and not math.isinf(v):
            tot_loss += v * n
            tot_tok += n
    return math.exp(min(tot_loss / max(tot_tok, 1), 20.0))


@torch.no_grad()
def evaluate_thai(model, tok, cohorts, up_to, thai_paras, en_paras, device, use_amp, amp_dtype):
    model.eval()
    eff_hits, para_hits, spec_hits = [], [], []
    r1_hits = []
    for r in range(up_to):
        for f in cohorts[r]:
            e_new = seq_avg_logprob(model, tok, f["prompt"], f["target_new"], device, use_amp, amp_dtype)
            e_old = seq_avg_logprob(model, tok, f["prompt"], f["target_true"], device, use_amp, amp_dtype)
            hit = float(e_new > e_old)
            eff_hits.append(hit)
            if r == 0:
                r1_hits.append(hit)

            p_new = seq_avg_logprob(model, tok, f["paraphrase"], f["target_new"], device, use_amp, amp_dtype)
            p_old = seq_avg_logprob(model, tok, f["paraphrase"], f["target_true"], device, use_amp, amp_dtype)
            para_hits.append(float(p_new > p_old))

            s_true = seq_avg_logprob(model, tok, f["nb_prompt"], f["nb_true"], device, use_amp, amp_dtype)
            s_new = seq_avg_logprob(model, tok, f["nb_prompt"], f["target_new"], device, use_amp, amp_dtype)
            spec_hits.append(float(s_true > s_new))

    eff = 100.0 * float(np.mean(eff_hits))
    para = 100.0 * float(np.mean(para_hits))
    spec = 100.0 * float(np.mean(spec_hits))
    hm = 3.0 / (1.0 / max(eff, 1e-6) + 1.0 / max(para, 1e-6) + 1.0 / max(spec, 1e-6))
    th_ppl = eval_ppl(model, tok, thai_paras, device, use_amp, amp_dtype)
    en_ppl = eval_ppl(model, tok, en_paras, device, use_amp, amp_dtype)
    return dict(
        eff=eff, r1_eff=100.0 * float(np.mean(r1_hits)), para=para, spec=spec,
        hm_score=hm, thai_ppl=th_ppl, en_ppl=en_ppl,
    )


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    # Use bilingual Thai+English starters inside dreamnull's ephemeral self-nullspace!
    dn_ns.GENERAL_STARTERS[:] = THAI_STARTERS

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_dtype = amp_dtype if (use_amp and args.frozen_half) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype, low_cpu_mem_usage=True).to(device)
    n_layers = len(model.model.layers)
    edit_layers = list(range(args.memit_start, args.memit_start + 5))

    # Upcast editable layers to FP32 & keep clean base copy for exact reset between modes
    edit_names = {f"model.layers.{l}.mlp.{m}.weight" for l in edit_layers for m in ("gate_proj", "up_proj", "down_proj")}
    for n, p in model.named_parameters():
        if n in edit_names and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)
    base_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in edit_names}
    total_params = sum(p.numel() for p in model.parameters())

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    en_paras = [t.strip() for t in ds_wt["text"] if len(t.strip()) > 160][:30]

    base_th_ppl = eval_ppl(model, tok, THAI_FLUENCY_PARAGRAPHS, device, use_amp, amp_dtype)
    base_en_ppl = eval_ppl(model, tok, en_paras, device, use_amp, amp_dtype)

    # Filter Thai facts where base model genuinely prefers ground-truth Thai answer (same unbiased protocol as CounterFact)
    valid_facts = []
    for f in THAI_FACT_BANK:
        lp_t = seq_avg_logprob(model, tok, f["prompt"], f["target_true"], device, use_amp, amp_dtype)
        lp_n = seq_avg_logprob(model, tok, f["prompt"], f["target_new"], device, use_amp, amp_dtype)
        nb_t = seq_avg_logprob(model, tok, f["nb_prompt"], f["nb_true"], device, use_amp, amp_dtype)
        nb_n = seq_avg_logprob(model, tok, f["nb_prompt"], f["target_new"], device, use_amp, amp_dtype)
        if lp_t > lp_n and nb_t > nb_n:
            valid_facts.append(f)

    n_rounds = 4
    per_round = len(valid_facts) // n_rounds
    valid_facts = valid_facts[: n_rounds * per_round]
    print(
        f"[THAI BENCHMARK] {args.model} | layers={edit_layers} | valid_thai_facts={len(valid_facts)} ({n_rounds}x{per_round}) | "
        f"base_Thai_PPL={base_th_ppl:.2f} | base_EN_PPL={base_en_ppl:.2f}",
        flush=True,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(valid_facts)).tolist()
        ordered = [valid_facts[i] for i in order]
        cohorts = [ordered[r * per_round : (r + 1) * per_round] for r in range(n_rounds)]

        for mode in args.modes:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in base_state:
                        p.data.copy_(base_state[n].to(p.device, dtype=p.dtype))

            t0 = time.perf_counter()
            if mode == "NoCov-CF":
                # Zero-nullspace ablation using exact same DreamNull closed-form step with U = empty
                empty_bases = {l: torch.zeros((model.model.layers[l].mlp.down_proj.in_features, 0)) for l in edit_layers}
                cfg = DreamNullConfig(mode="cf", edit_layers=edit_layers, lam=None, auto_lam_ratio=args.auto_lam_ratio, seed=seed)
                for r in range(n_rounds):
                    reqs = [
                        type("Req", (), dict(prompt=f["prompt"], subject=f["subject"], target_new=f["target_new"]))()
                        for f in cohorts[r]
                    ]
                    # Reuse EditRequest directly
                    from dreamnull import EditRequest
                    reqs = [EditRequest(prompt=f["prompt"], subject=f["subject"], target_new=f["target_new"]) for f in cohorts[r]]
                    apply_closed_form_dreamnull(model, tok, reqs, edit_layers, empty_bases, None, device, cfg, use_amp, amp_dtype)
                lam_sample = -1.0
            else:
                cfg_mode = {"DreamNull-CF": "cf", "DreamNull-CF-Kp": "cf-kp", "DreamNull-MidFT": "mid-ft"}[mode]
                cfg = DreamNullConfig(
                    mode=cfg_mode,
                    edit_layers=edit_layers,
                    lam=None,
                    auto_lam_ratio=args.auto_lam_ratio,
                    ft_steps=35,
                    ft_lr=3e-5,
                    seed=seed,
                )
                editor = DreamNullEditor(model, tok, config=cfg)
                lam_sample = -1.0
                for r in range(n_rounds):
                    edits = [
                        dict(prompt=f["prompt"], subject=(None if cfg_mode == "mid-ft" else f["subject"]), target_new=f["target_new"])
                        for f in cohorts[r]
                    ]
                    res = editor.edit(edits)
                    if res.lam_per_layer:
                        lam_sample = float(np.mean(list(res.lam_per_layer.values())))

            assert sum(p.numel() for p in model.parameters()) == total_params
            ev = evaluate_thai(model, tok, cohorts, n_rounds, THAI_FLUENCY_PARAGRAPHS, en_paras, device, use_amp, amp_dtype)
            elapsed = time.perf_counter() - t0
            row = dict(model=args.model, seed=seed, mode=mode, n_edits=len(valid_facts), auto_lam=lam_sample, elapsed_s=elapsed, **ev)
            rows.append(row)
            print(
                f"  [THAI s={seed}] {mode:16s} | HM={ev['hm_score']:5.2f} | Eff={ev['eff']:5.1f}% (R1={ev['r1_eff']:4.0f}) | "
                f"Para={ev['para']:5.1f}% | Spec={ev['spec']:5.1f}% | ThPPL={ev['thai_ppl']:5.2f} | EnPPL={ev['en_ppl']:5.2f} | "
                f"AutoLam={lam_sample:5.1f} | {elapsed:.1f}s",
                flush=True,
            )

            # Print real qualitative Thai before/after generations on seed 42 for DreamNull-CF-Kp
            if seed == args.seeds[0] and mode == "DreamNull-CF-Kp":
                print("\n  [QUALITATIVE THAI GENERATIONS AFTER 4 CONTINUAL ROUNDS — DreamNull-CF-Kp]", flush=True)
                for sample in cohorts[0][:4]:
                    inp = tok(sample["prompt"], return_tensors="pt").to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        g = model.generate(**inp, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
                    gen_txt = tok.decode(g[0], skip_special_tokens=True).replace("\n", " ")
                    nb_inp = tok(sample["nb_prompt"], return_tensors="pt").to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        gn = model.generate(**nb_inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
                    nb_txt = tok.decode(gn[0], skip_special_tokens=True).replace("\n", " ")
                    print(f"    Edited (old={sample['target_true']} -> new={sample['target_new']}): {gen_txt}", flush=True)
                    print(f"    Unedited neighbor (expect={sample['nb_true']}): {nb_txt}", flush=True)
                print("", flush=True)

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    csv_path = out_dir / "runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"ALL DONE! Saved {len(rows)} rows to {csv_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    p.add_argument("--modes", type=str, nargs="+", default=["NoCov-CF", "DreamNull-CF", "DreamNull-CF-Kp", "DreamNull-MidFT"])
    p.add_argument("--memit_start", type=int, default=4)
    p.add_argument("--auto_lam_ratio", type=float, default=0.65)
    p.add_argument("--frozen_half", action="store_true")
    p.add_argument("--out", type=str, default="results/thai_4r_qwen25_15b")
    run(p.parse_args())
