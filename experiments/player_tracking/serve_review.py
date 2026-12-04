"""Loopback static review server with seekable WebM byte ranges."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re

class ReviewHandler(SimpleHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def send_head(self):
        self.remaining=None
        path=Path(self.translate_path(self.path)).resolve()
        if not path.is_relative_to(Path(self.directory).resolve()):self.send_error(403);return None
        if path.suffix.lower()!='.webm' or not path.is_file():return super().send_head()
        size=path.stat().st_size;request=self.headers.get('Range');start,end=0,size-1
        if request:
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',request)
            valid=match is not None and any(match.groups())
            if valid:
                left,right=match.groups()
                if left:start=int(left);end=min(int(right),size-1) if right else size-1
                else:start=max(0,size-int(right));end=size-1
                valid=0<=start<=end<size
            if not valid:
                self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers();return None
        stream=path.open('rb');stream.seek(start);self.remaining=end-start+1
        self.send_response(206 if request else 200);self.send_header('Content-Type','video/webm');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(self.remaining))
        if request:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers();return stream
    def copyfile(self,source,outputfile):
        try:
            if self.remaining is None:return super().copyfile(source,outputfile)
            while self.remaining:
                chunk=source.read(min(self.remaining,256*1024))
                if not chunk:break
                outputfile.write(chunk);self.remaining-=len(chunk)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass

class ReviewServer(ThreadingHTTPServer):
    # Browsers can open image/context/range requests together. Windows needs
    # a backlog larger than the socketserver default of five connections.
    request_queue_size=64

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True);parser.add_argument('--port',type=int,default=8807);args=parser.parse_args()
    server=ReviewServer(('127.0.0.1',args.port),partial(ReviewHandler,directory=str(args.directory.resolve())))
    print(f'Review: http://127.0.0.1:{args.port}/review/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=='__main__':main()
