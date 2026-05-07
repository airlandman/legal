import re
from utils import logger
from pathlib import Path
import pdfplumber
from docx import Document


class File_parser:
    def __init__(self, source_path, output_dir="cleaned_data"):
        """
        初始化
        :param source_path: 源文件路径（可以是文件或文件夹）
        :param output_dir: 清洗后文件的保存目录
        """
        self.source_path = Path(source_path)
        self.output_dir = Path(output_dir)
        self.supported_extensions = {'.pdf', '.docx', '.txt'}

        # 自动创建输出目录
        self.output_dir.mkdir(exist_ok=True)
        logger.info(f"初始化完成。日志保存目录: {self.output_dir}")

    # --- 核心入口：清洗并导出 ---
    def run(self) -> list:
        """
        主流程：扫描文件 -> 清洗 -> 保存 -> 返回新文件路径列表
        """
        if not self.source_path.exists():
            logger.error(f"源路径不存在: {self.source_path}")
            return []

        # 1. 获取所有待处理文件
        files = self.get_all_files()
        if not files:
            logger.error(f"未找到支持格式的文件")
            return []

        logger.info(f"🔍 发现 {len(files)} 个文件，开始清洗...\n")

        cleaned_file_paths = []

        # 2. 逐个处理
        for file_path in files:
            try:
                # 计算输出路径（保持相对目录结构）
                # 如果是单文件，直接放在输出目录下；如果是目录，保留子目录结构
                if self.source_path.is_file():
                    relative_path = file_path.name
                else:
                    relative_path = file_path.relative_to(self.source_path)

                save_path = self.output_dir / relative_path

                # 确保子目录存在
                save_path.parent.mkdir(parents=True, exist_ok=True)

                # 执行清洗并保存
                if self.clean_and_save(file_path, save_path):
                    cleaned_file_paths.append(str(save_path))

            except Exception as e:
                logger.error(f"处理 {file_path} 时发生错误: {e}")

        logger.info(f"\n✅ 清洗完成！共处理 {len(cleaned_file_paths)} 个文件。")
        logger.info(f"📂 结果已保存至: {self.output_dir}")
        return cleaned_file_paths

    # --- 文件遍历逻辑 ---
    def get_all_files(self):
        files_to_process = []
        if self.source_path.is_dir():
            for ext in self.supported_extensions:
                files_to_process.extend(self.source_path.rglob(f'*{ext}'))
        elif self.source_path.is_file() and self.source_path.suffix.lower() in self.supported_extensions:
            files_to_process.append(self.source_path)
        return files_to_process

    # --- 核心清洗逻辑 ---
    def clean_and_save(self, input_path: Path, output_path: Path):
        """
        读取 -> 清洗 -> 写入
        """
        logger.info(f"正在处理: {input_path}")

        # 1. 读取原始内容
        raw_text = self.read_file(input_path)
        if not raw_text:
            return False

        # 2. 执行清洗
        cleaned_text = self.deep_clean(raw_text)

        if not cleaned_text.strip():
            logger.warning(f"   ⚠️ 清洗后内容为空，跳过: {input_path}")
            return False

        # 3. 保存为纯文本文件 (为了方便后续统一分块，建议统一存为 .txt)
        # 如果你想保留原格式，可以修改后缀逻辑
        final_output_path = output_path.with_suffix('.txt')

        try:
            with open(final_output_path, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)
            logger.info(f"   ✅ 已保存: {final_output_path}")
            return True
        except Exception as e:
            logger.error(f"   ❌ 保存失败: {e}")
            return False

    def read_file(self, file_path: Path):
        """读取不同格式的文件"""
        try:
            if file_path.suffix == '.pdf':
                return self._parse_pdf(file_path)
            elif file_path.suffix == '.docx':
                return self._parse_docx(file_path)
            elif file_path.suffix == '.txt':
                return self._parse_txt(file_path)
        except Exception as e:
            logger.error(f"   ❌ 读取错误: {e}")
        return ""

    def _parse_pdf(self, file_path):
        text_list = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text: text_list.append(text)
        return "\n".join(text_list)

    def _parse_docx(self, file_path):
        doc = Document(file_path)
        full_content = []

        # 1. 提取段落
        for para in doc.paragraphs:
            if para.text.strip():
                full_content.append(para.text.strip())

        # 2. 【重要】提取表格 - RAG中表格往往包含高价值信息
        for table in doc.tables:
            table_data = []
            for row in table.rows:
                # 将单元格内容用竖线连接，模拟Markdown表格格式
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    table_data.append(row_text)
            if table_data:
                # 给表格加上标记，让LLM知道这是表格
                full_content.append(f"\n[表格内容开始]\n" + "\n".join(table_data) + "\n[表格内容结束]\n")

        return "\n".join(full_content)

    def _parse_txt(self, file_path):
        # 尝试多种编码读取
        for enc in ['utf-8', 'gbk', 'gb2312']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        return ""

    def deep_clean(self, text):
        """
        执行深度清洗规则
        """
        target_marker = "第一条"
        start_index = text.find(target_marker)

        if start_index == -1:
            logger.warning("未找到'第一条'，跳过处理")
            return text
        # 2. 截取“第一条”之前的所有文本（这通常包含了目录 + 正文第一章标题 + 中间的杂项）
        text_before_first_article = text[:start_index]
        # 3. 在这段文本中，寻找最后一个“第...章”
        # 我们使用正则查找所有匹配，然后取最后一个
        # 匹配模式：第 + 中文数字/阿拉伯数字 + 章
        chapter_pattern_1 = r"第[一二三四五六七八九十\d]+编"
        chapter_pattern_2 = r"第[一二三四五六七八九十\d]+章"
        matches = list(re.finditer(chapter_pattern_1, text_before_first_article))

        if matches:
            # 取最后一个匹配项的位置（即正文的第一章，而不是目录里的第一章）
            last_chapter_match = matches[-1]
            # 从“第一章”开始截取，直到“第一条”及后续内容
            final_start = last_chapter_match.start()
            cleaned_text = text[final_start:]
            logger.debug("✅ 成功通过回溯法定位正文第一编")
        else:
            matches = list(re.finditer(chapter_pattern_2, text_before_first_article))
            if matches:
                # 取最后一个匹配项的位置（即正文的第一章，而不是目录里的第一章）
                last_chapter_match = matches[-1]
                # 从“第一章”开始截取，直到“第一条”及后续内容
                final_start = last_chapter_match.start()
                cleaned_text = text[final_start:]
                logger.debug("✅ 成功通过回溯定位正文第一章")
            else:
                cleaned_text = text[start_index:]
                logger.warning("⚠️ 未找到章节标题，请检查文件格式")
        # 1. 去除页眉页脚 (例如 "第 x 页")
        text = re.sub(r'第\s*[一二三四五六七八九十\d]+\s*页', '', cleaned_text)

        # 2. 去除特殊字符和多余空白
        text = re.sub(r'[^\w\s\u4e00-\u9fff,.:;()""'']', '', text)  # 保留中文、英文、数字和常用标点

        # 3. 规范化换行符 (将多个换行符合并为一个)
        text = re.sub(r'\n\s*\n', '\n', text)

        # 4. 去除首尾空格
        return text.strip()


# --- 使用示例 ---
if __name__ == "__main__":
    # 1. 初始化：指定源文件夹和输出文件夹
    parser = File_parser(source_path=r'./F:\pythonproject\legal\legal_docx', output_dir='F:\pythonproject\legal\data\cleaned_output')

    # 2. 运行清洗
    cleaned_files = parser.run()

    # 3. 这里就可以接你的分块函数了
    if cleaned_files:
        print("\n" + "=" * 30)
        print("👉 接下来你可以将这些文件传给你的分块函数：")
        for f in cleaned_files[:3]:  # 仅打印前3个示例
            print(f"- {f}")