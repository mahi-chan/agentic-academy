---
name: qax-os/excelize
kind: repo
url: 'https://github.com/qax-os/excelize'
area: Data science
addedOn: '2026-12-27'
description: Go language library for reading and writing Microsoft Excel™ (XLAM / XLSM / XLSX / XLTM / XLTX) spreadsheets
tags:
  - agent
  - ai
  - analytics
  - chart
  - ecma-376
whyUseful: |
  **21k stars** on GitHub, written mostly in Go, BSD-3-Clause license, last updated 2026-12-27.

  Topics: `agent`, `ai`, `analytics`, `chart`, `ecma-376`, `excel`, `excelize`, `formula`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  go get github.com/xuri/excelize
  ```

  - If your packages are managed using [Go Modules](https://go.dev/blog/using-go-modules), please install with following command.

  ```bash
  go get github.com/xuri/excelize/v2
  ```

  Full and current steps are in the [README](https://github.com/qax-os/excelize#readme).
usage: |
  **Installation**
  ```bash
  go get github.com/xuri/excelize
  ```

  - If your packages are managed using [Go Modules](https://go.dev/blog/using-go-modules), please install with following command.

  ```bash
  go get github.com/xuri/excelize/v2
  ```

  **Create spreadsheet**
  Here is a minimal example usage that will create spreadsheet file.

  ```go
  package main

  import (
      "fmt"

      "github.com/xuri/excelize/v2"
  )

  func main() {
      f := excelize.NewFile()
      defer func() {
          if err := f.Close(); err != nil {
              fmt.Println(err)
          }
      }()
      // Create a new sheet.
      index, err := f.NewSheet("Sheet2")
      if err != nil {
          fmt.Println(err)
          return
      }
      // Set value of a cell.
      f.SetCellValue("Sheet2", "A2", "Hello world.")
      f.SetCellValue("Sheet1", "B2", 100)
      // Set active sheet of the workbook.
      f.SetActiveSheet(index)
      // Save spreadsheet by the given path.
      if err := f.SaveAs("Book1.xlsx"); err != nil {
          fmt.Println(err)
      }
  }
  ```
---
