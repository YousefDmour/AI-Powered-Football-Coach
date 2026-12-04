"""Build019 review using verified016 rendering, with current experiment wording."""
import argparse
import json
from pathlib import Path
import re
from experiments.integrated.build_review_016 import build as render
from experiments.integrated.assess_016 import digest


def build(replay,report,output,players=None):
    output=Path(output)
    manifest=render(Path(replay),Path(report),output,Path(players) if players else None)
    page_file=output/'index.html';page=page_file.read_text(encoding='utf-8')
    page=re.sub(r'<p class="note">تجربة اختيارية:.*?</p>','',page,count=1)
    old='<h1>اختبار النظام على مقطع جديد مدته 30 ثانية</h1>'
    new='<h1>مراجعة تجربة تحسين تتبع الكرة 019</h1><p class="note">البنفسجي رصد أضافته النسخة الجديدة فوق النسخة السابقة. هذه مراجعة على مقطع تطوير؛ راجع تقرير المقارنة لمعرفة التحسن والأخطاء. السماوي مرجع المصدر للتقييم فقط وقد يحتوي على علامات مزاحة.</p>'
    if old not in page:raise ValueError('Underlying review template changed')
    page=page.replace(old,new)
    page=page.replace('مقطع جديد من مباراة سبق استخدامها في التطوير. لا تمثل هذه النتيجة اختبار مباراة كاملة أو مباراة غير مرئية سابقًا.',
        'المقطع من مباراة سبق استخدامها في التطوير. هذه النتيجة لا تثبت دقة مباراة كاملة أو الاستحواذ الرسمي أو التشغيل المباشر.')
    page_file.write_text(page,encoding='utf-8')
    manifest.update(presentation_wrapper_sha256=digest(Path(__file__)),html_sha256=digest(page_file),experiment='context019',
        limits='Development review; raw provider references may contain localized temporal/coarse annotation error.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--players',type=Path);args=parser.parse_args();build(**vars(args))

if __name__=='__main__':main()
