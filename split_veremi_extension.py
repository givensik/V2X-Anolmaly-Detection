"""
VeReMi Extension Simple CSV 파일을 Attack_type별로 분할하는 스크립트
"""
import csv
import os
from pathlib import Path
from collections import defaultdict

def split_veremi_extension_by_attack_type(input_file="VeReMi_Exetention_Data/veremi_extension_simple.csv", 
                                         output_dir="split_veremi_extension"):
    """
    VeReMi Extension CSV 파일을 Attack_type별로 분할
    
    Args:
        input_file (str): 입력 CSV 파일 경로
        output_dir (str): 출력 디렉토리
    """
    
    # 출력 디렉토리 생성
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Processing file: {input_file}")
    
    # Attack type별 데이터 카운트
    attack_type_counts = defaultdict(int)
    
    # Attack type별 파일 핸들러 딕셔너리
    file_handlers = {}
    csv_writers = {}
    
    try:
        with open(input_file, 'r', encoding='utf-8') as infile:
            reader = csv.DictReader(infile)
            
            # 헤더 정보 출력
            headers = reader.fieldnames
            print(f"CSV Headers: {headers}")
            
            # 각 행을 처리
            for row_num, row in enumerate(reader, 1):
                attack_type = row['Attack_type'].strip()
                attack_type_counts[attack_type] += 1
                
                # 파일명 생성 (특수문자 제거 및 공백을 언더스코어로 변경)
                safe_filename = attack_type.replace(' ', '_').replace('/', '_').replace('\\', '_')
                safe_filename = ''.join(c for c in safe_filename if c.isalnum() or c in ('_', '-'))
                output_filename = f"{safe_filename}.csv"
                output_path = os.path.join(output_dir, output_filename)
                
                # 새로운 attack type인 경우 파일 생성
                if attack_type not in file_handlers:
                    file_handlers[attack_type] = open(output_path, 'w', newline='', encoding='utf-8')
                    csv_writers[attack_type] = csv.DictWriter(file_handlers[attack_type], fieldnames=headers)
                    csv_writers[attack_type].writeheader()
                    print(f"Created file for '{attack_type}': {output_path}")
                
                # 해당 attack type 파일에 행 쓰기
                csv_writers[attack_type].writerow(row)
                
                # 진행상황 출력 (매 10만 행마다)
                if row_num % 100000 == 0:
                    print(f"Processed {row_num:,} rows...")
    
    finally:
        # 모든 파일 핸들러 닫기
        for handler in file_handlers.values():
            handler.close()
    
    # 결과 출력
    print(f"\nData splitting completed!")
    print(f"Total rows processed: {sum(attack_type_counts.values()):,}")
    print(f"Files created in '{output_dir}' directory:")
    print("-" * 60)
    
    for attack_type, count in sorted(attack_type_counts.items()):
        safe_filename = attack_type.replace(' ', '_').replace('/', '_').replace('\\', '_')
        safe_filename = ''.join(c for c in safe_filename if c.isalnum() or c in ('_', '-'))
        print(f"  {safe_filename}.csv: {count:,} rows ({attack_type})")

def analyze_veremi_extension_data(input_file="VeReMi_Exetention_Data/veremi_extension_simple.csv"):
    """
    VeReMi Extension 데이터의 공격 타입 분포 분석
    """
    print("Analyzing VeReMi Extension data distribution...")
    print("=" * 60)
    
    attack_type_counts = defaultdict(int)
    total_rows = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile:
        reader = csv.DictReader(infile)
        
        for row in reader:
            attack_type = row['Attack_type'].strip()
            attack_type_counts[attack_type] += 1
            total_rows += 1
    
    print(f"Total rows: {total_rows:,}")
    print(f"Unique attack types: {len(attack_type_counts)}")
    print("\nAttack type distribution:")
    print("-" * 60)
    
    # 빈도순으로 정렬
    for attack_type, count in sorted(attack_type_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_rows) * 100
        print(f"  {attack_type:<25}: {count:>8,} rows ({percentage:>5.1f}%)")

def create_attack_type_summary():
    """
    공격 타입별 요약 정보 생성
    """
    output_dir = "split_veremi_extension"
    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' not found. Please run the split function first.")
        return
    
    print("\nCreating attack type summary...")
    summary_data = []
    
    for filename in os.listdir(output_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(output_dir, filename)
            
            # 파일의 행 수 계산
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                row_count = sum(1 for row in reader) - 1  # 헤더 제외
            
            attack_type = filename.replace('.csv', '').replace('_', ' ')
            summary_data.append((attack_type, row_count, filename))
    
    # 요약 파일 생성
    summary_file = os.path.join(output_dir, "attack_type_summary.csv")
    with open(summary_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Attack_Type', 'Row_Count', 'Filename'])
        
        for attack_type, count, filename in sorted(summary_data, key=lambda x: x[1], reverse=True):
            writer.writerow([attack_type, count, filename])
    
    print(f"Summary saved to: {summary_file}")

if __name__ == "__main__":
    input_csv = "VeReMi_Exetention_Data/veremi_extension_simple.csv"
    
    if not os.path.exists(input_csv):
        print(f"Error: Input file '{input_csv}' not found!")
        print("Please make sure the file exists in the correct location.")
    else:
        print("VeReMi Extension Attack Type Splitter")
        print("=" * 50)
        
        # 1. 데이터 분석
        analyze_veremi_extension_data(input_csv)
        
        print("\n" + "=" * 50)
        
        # 2. 데이터 분할
        split_veremi_extension_by_attack_type(input_csv)
        
        print("\n" + "=" * 50)
        
        # 3. 요약 정보 생성
        create_attack_type_summary()
        
        print("\nProcess completed successfully!")